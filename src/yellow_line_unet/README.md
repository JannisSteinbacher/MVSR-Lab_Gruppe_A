# yellow_line_unet – Linienerkennung und Spurfolge

Dieses Paket lässt den TurtleBot3 zwischen den gelben Bodenlinien der Lagerhalle fahren.
Es enthält zwei Teile:

1. **Linienerkennung:** Ein U-Net segmentiert im Kamerabild die gelben Linien und die
   gelb-braunen Säulen. Die Trainingsdaten werden automatisch über eine Farbschwelle
   beschriftet.
2. **Spurfolge:** Die Maske wird in eine Draufsicht in Metern umgerechnet. In der freien
   Fläche zwischen den Linien wird die Mittelachse (das „Skelett“) berechnet. Der Roboter
   fährt sie mit Pure Pursuit ab, wählt an Kreuzungen zufällig einen Ausgang und dreht in
   Sackgassen um.

Diese README beschreibt die komplette Logik. Installation und Gesamtsystem stehen in der
[Haupt-README](../../README.md).

## Inhalt

1. [Überblick](#1-überblick)
2. [Dateien](#2-dateien)
3. [Teil A: Linienerkennung mit dem U-Net](#3-teil-a-linienerkennung-mit-dem-u-net)
4. [Teil B: Draufsicht](#4-teil-b-draufsicht)
5. [Teil C: Wegsuche über das Skelett (skelett.py)](#5-teil-c-wegsuche-über-das-skelett-skelettpy)
6. [Teil D: Spurfolge (spur_folgen.py)](#6-teil-d-spurfolge-spur_folgenpy)
7. [Starten](#7-starten)
8. [Parameter](#8-parameter)
9. [Topics](#9-topics)
10. [Grenzen](#10-grenzen)

---

## 1. Überblick

```
/camera/image_raw (640×480, BGR)
        │
        ▼
detect (U-Net, ResNet18)          Wahrscheinlichkeit je Pixel: Linie, Säule
        │  Schwelle 0.5, Säulen zählen als Linie
        ▼
/yellow_lines/mask (mono8, 0 / 200 Säule / 255 Linie)
        │
        ▼
spur_folgen
  1. Draufsicht (100 px/m, 2,5 m × 3 m)
  2. skelett.find_way: Skelett der freien Fläche → Weg bis zur ersten Kreuzung + Ausgänge
  3. find_wall: Sackgasse?
  4. Zustandsautomat FOLGEN / KREUZUNG / WAND
  5. Pure Pursuit (20 Hz) auf dem Weg in Odometrie-Koordinaten
        │                         ▲
        ▼                         │ /odom (Radodometrie)
/cmd_vel (TwistStamped)     /lane/birdseye (Debug-Bild)
```

Im Gesamtsystem (`dl_autonomous_driving/autonomous_driving.launch.py`) wird `/cmd_vel` von
`spur_folgen` auf `/cmd_vel_lane` umgeleitet. Der Node `person_stop` gibt den Befehl dann
nur weiter, wenn keine Person im Weg ist.

## 2. Dateien

| Datei | Aufgabe |
|---|---|
| [yellow_line_unet/common.py](yellow_line_unet/common.py) | Gemeinsame Pfade, Netzgröße, HSV-Bereiche, Modell, Vorverarbeitung, Säulen-Logik |
| [yellow_line_unet/collect_node.py](yellow_line_unet/collect_node.py) | Node `collect`: Kamerabilder + automatische Labels speichern |
| [yellow_line_unet/relabel.py](yellow_line_unet/relabel.py) | `relabel`: Labels nach Änderung der HSV-Bereiche neu erzeugen |
| [yellow_line_unet/train.py](yellow_line_unet/train.py) | `train`: U-Net trainieren |
| [yellow_line_unet/detect_node.py](yellow_line_unet/detect_node.py) | Node `detect`: Live-Segmentierung |
| [yellow_line_unet/skelett.py](yellow_line_unet/skelett.py) | Wegsuche: Skelett, Graph, Kreuzungen (ohne ROS) |
| [yellow_line_unet/spur_folgen.py](yellow_line_unet/spur_folgen.py) | Node `spur_folgen`: Draufsicht, Sackgasse, Zustandsautomat, Pure Pursuit |
| [launch/spur_folgen.launch.py](launch/spur_folgen.launch.py) | Startet `detect` + `spur_folgen` mit allen Parametern |
| `scripts/*` | Startskripte für `ros2 run` (siehe unten) |
| `models/yellow_lines_unet.pt` | Trainiertes U-Net (2 Klassen) |
| `data/` | Trainingsdaten: `images/` und `masks/` (219 Paare). `pillars/` erzeugt `relabel` (3.3), `test/` ist ein optionaler Ordner für weitere Bilder mit denselben Unterordnern |

**Warum `scripts/` statt Entry-Points:** Die Nodes werden als einfache Skripte mit
`#!/usr/bin/env python3` installiert. Dadurch läuft jeder Node mit dem Python der gerade
aktiven Umgebung, in der PyTorch installiert ist, und nicht mit dem System-Python.

---

## 3. Teil A: Linienerkennung mit dem U-Net

### 3.1 Idee: automatische Labels aus einer Farbschwelle

Bilder von Hand zu beschriften wäre sehr aufwendig. In der Simulation lassen sich die Linien
aber über ihre Farbe gut finden. Deshalb erzeugt eine **HSV-Farbschwelle** die Labels, und
das U-Net lernt daraus eine robustere Erkennung. Es lernt die Form der Linien mit und kommt
dadurch besser mit Schatten und ähnlich gefärbten Objekten zurecht.

**HSV-Bereiche** ([common.py](yellow_line_unet/common.py)), in der Simulation gemessen:

| Objekt | H (0–179) | S | V | Ergebnis |
|---|---|---|---|---|
| Linie, beleuchtet | 25 | 255 | ~215 | Linie |
| Linie, im Schatten | 24 | 255 | 100–130 | Linie |
| Säulen | 17–21 | ~255 | | eigene Klasse „Säule“ |
| Maschinensockel | 22–23 | | | fällt raus |
| Kartons | ~19 | ~85–165 | | fällt raus |

- **Linie:** `HSV_LOW = (24, 180, 60)` bis `HSV_HIGH = (27, 255, 255)`. Danach entfernt ein
  Opening (3×3) einzelne Störpixel und ein Closing (3×3) schließt kleine Lücken.
- **Säule:** `PILLAR_LOW = (17, 200, 40)` bis `PILLAR_HIGH = (21, 255, 255)`, Opening 5×5,
  Closing 9×9. Flecken unter `PILLAR_MIN_AREA = 1500` px werden entfernt.

**Warum Säulen eine eigene Klasse sind:** Säulen verdecken Bodenlinien. Hinter einer Säule
hätte die Linie eine Lücke, durch die die Wegsuche einen falschen Ausgang finden würde.
Deshalb zählen Säulen später immer als Wand (`merge_pillars`), auch wenn sie im Bild keine
Linie berühren. Das hinge sonst vom Blickwinkel ab: Beim Vorbeifahren würde eine Säule
plötzlich ignoriert, und der Weg spränge.

### 3.2 Daten sammeln: `collect`

```bash
ros2 run yellow_line_unet collect --ros-args -p interval:=0.5
```

Während der Roboter fährt (z. B. per Teleop), speichert der Node alle `interval` Sekunden:

- `data/images/<zeitstempel>.png`: das Kamerabild
- `data/masks/<zeitstempel>.png`: Linienmaske aus der HSV-Schwelle (0/255)
- `data/pillars/<zeitstempel>.png`: Säulenmaske (0/255)

Alle drei Dateien haben denselben Namen, darüber findet `train` die Paare. Es wird PNG
benutzt, weil JPEG in den Masken Zwischenwerte erzeugen würde. Mit `min_yellow_pixels`
lassen sich Bilder mit zu wenig Gelb verwerfen (Standard 0 = alles speichern).

**Speicherort:** Daten und Modell liegen im **Quellordner** des Pakets, nicht im
`install/`-Ordner, damit sie ein `colcon build` überleben. Der Pfad kommt aus der
Umgebungsvariable `YELLOW_LINE_UNET_DIR`. **Vor `collect`, `relabel` und `train` im
Hauptordner des Repositorys setzen**, sonst gilt ein fest eingetragener Standardpfad in
`common.py`, der auf anderen Rechnern nicht passt:

```bash
source setup_env.sh
export YELLOW_LINE_UNET_DIR="$PWD/src/yellow_line_unet"
```

Für den Betrieb (`detect`) ist das nicht nötig: Ohne Modell im Quellordner wird das beim
`colcon build` installierte geladen.

### 3.3 Labels neu erzeugen: `relabel`

```bash
ros2 run yellow_line_unet relabel                              # Linien- und Säulen-Labels
ros2 run yellow_line_unet relabel --nur-saeulen                # nur data/pillars
ros2 run yellow_line_unet relabel --nur-saeulen --with-test    # zusätzlich data/test
```

Nach einer Änderung der HSV-Bereiche bekommen alle gespeicherten Bilder neue Labels, ohne
dass man neu aufnehmen muss. Braucht weder ROS noch die Simulation.

### 3.4 Training: `train`

Das trainierte Modell liegt im Repository, für den Betrieb ist kein Training nötig. Zum
Trainieren zuerst `YELLOW_LINE_UNET_DIR` setzen (3.2), `albumentations` installieren und die
Säulen-Labels erzeugen:

```bash
pip install --no-deps albumentations==2.0.8 albucore==0.0.24 stringzilla==3.12.6 simsimd==6.5.16
pip install pydantic
ros2 run yellow_line_unet relabel --nur-saeulen
```

`--no-deps` ist wichtig: Sonst installiert pip ein zweites OpenCV und numpy 2 in die `.venv`,
und `cv_bridge` funktioniert nicht mehr. Beim ersten Training werden die ImageNet-Gewichte
des Encoders heruntergeladen. Das neue Modell überschreibt `models/yellow_lines_unet.pt`.

```bash
ros2 run yellow_line_unet train --epochs 30
ros2 run yellow_line_unet train --with-test    # data/test zusätzlich zum Training verwenden
```

| Punkt | Umsetzung |
|---|---|
| Modell | `segmentation_models_pytorch.Unet` mit **ResNet18**-Encoder, vortrainiert auf ImageNet |
| Ein-/Ausgabe | RGB 320×256 → 2 Kanäle (Logits): 0 = Linie, 1 = Säule |
| Netzgröße | 320×256, durch 32 teilbar, weil das U-Net die Auflösung 5-mal halbiert |
| Vorverarbeitung | skalieren, BGR→RGB, /255, ImageNet-Mittelwert und -Standardabweichung (`to_tensor`) |
| Aufteilung | 85 % Training, 15 % Validierung, fest gemischt mit Seed 0 |
| Augmentation (nur Training) | Spiegeln, Helligkeit/Kontrast, Farbton ±5 (Gelb bleibt Gelb), Sättigung/Helligkeit ±20, Zoom ±10 %, Drehung ±10°, Verschiebung ±5 %, Rauschen |
| Loss | **BCE + Dice**. BCE bewertet jedes Pixel einzeln. Dice bewertet die Überlappung und ist wichtig, weil Linien nur einen kleinen Teil des Bildes ausmachen. |
| Optimierer | AdamW, Lernrate 1e-3, Kosinus-Abfall über alle Epochen, Batch 16 |
| Auswertung | Validierungs-Loss und **IoU je Klasse** (Linie, Säule) nach jeder Epoche |
| Gespeichert | nur das Modell mit dem **niedrigsten Validierungs-Loss** → `models/yellow_lines_unet.pt` |

Geometrische Augmentationen werden auf Bild und Masken gemeinsam angewendet, damit sie
deckungsgleich bleiben. Farbänderungen wirken nur auf das Bild. Masken werden mit
`INTER_NEAREST` skaliert, damit keine Zwischenwerte entstehen.

### 3.5 Live-Erkennung: `detect`

Pro Kamerabild:

1. Vorverarbeitung wie im Training (`to_tensor`).
2. U-Net → Sigmoid → Wahrscheinlichkeit 0..1 je Pixel und Klasse.
3. Auf die Originalgröße 640×480 hochskalieren.
4. Schwelle `threshold = 0.5` → Maske 0/255 für Linie und Säule.
5. `merge_pillars`: Säulenflecken ab 1500 px werden zur Linienmaske hinzugefügt
   (`np.maximum`).
6. Veröffentlichen:
   - `/yellow_lines/mask` (mono8): Linie 255, Säule 200 (`PILLAR_VALUE`), sonst 0
   - `/yellow_lines/overlay` (bgr8): Kamerabild, Linien **magenta**, verwendete Säulen
     **orange**, zu kleine Säulenflecken **grau**
   - `/yellow_lines/camera_info`: die CameraInfo unverändert weitergeleitet, damit RViz
     die Ausgaben als Kamerabild anzeigen kann

Das Modell wird zuerst im Quellordner gesucht (frisch trainiert), sonst im
`install/share`-Ordner. Ältere Modelle mit nur einer Klasse laufen weiter, dann ohne
Säulen (`model_classes` liest die Anzahl Klassen aus den Gewichten).

---

## 4. Teil B: Draufsicht

Klasse `Draufsicht` in [spur_folgen.py](yellow_line_unet/spur_folgen.py).

Im Kamerabild sind Abstände verzerrt: Weit entfernte Linien liegen eng zusammen. In der
Draufsicht ist jeder Pixel gleich groß, und alle Längen lassen sich in Metern angeben.

### 4.1 Kameramodell

- **Lochkamera** mit quadratischen Pixeln: `fx = Breite/2 / tan(hfov/2)`, Bildmitte als
  Hauptpunkt.
- Kamera 0,21 m über dem Boden (0,20 m über `base_link` + 0,01 m), 0,08 m vor `base_link`,
  waagerecht (`cam_pitch = 0`), 60° horizontaler Öffnungswinkel.
- `project(X, Y)` rechnet einen Bodenpunkt (X nach vorne, Y nach links) in einen Bildpixel
  um.
- Aus den vier Ecken des Draufsicht-Rechtecks und ihren Bildpixeln wird eine
  **Homographie** `M` berechnet (`cv2.getPerspectiveTransform`). `warp()` wendet sie auf
  ein ganzes Bild an.

### 4.2 Ausschnitt und Koordinaten

| | Wert |
|---|---|
| nach vorne | 0,5 m (`x_min`) bis 3,0 m (`x_max`) vor der Kamera |
| zur Seite | ±1,5 m (`y_range`) |
| Auflösung | 100 px/m (`px_per_m`) → Bild 250 × 300 px |
| Koordinaten | `(row, col)`. Zeile 0 = 3,0 m (am weitesten vorne), letzte Zeile = 0,5 m |

Die Maske wird mit `nearest=True` entzerrt, damit die Werte bei 0/200/255 bleiben, und dann mit
`> 127` in bool umgewandelt.

### 4.3 Sichtbarer Bereich (`valid`)

Die Kamera sieht nur einen Keil von ±30°. Die Draufsicht ist aber ein Rechteck. `valid`
markiert, welche Pixel der Draufsicht wirklich im Kamerabild liegen (etwa 66 %):

| Abstand vor der Kamera | sichtbare Breite |
|---|---|
| 3,0 m | ±1,50 m (ganze Breite) |
| 2,0 m | ±1,15 m |
| 1,0 m | ±0,57 m |
| 0,5 m | ±0,29 m |

Links und rechts unten liegen also zwei **tote Winkel**. Bei einer Spurbreite von etwa
0,78 m sieht die Kamera die Linien erst ab etwa 0,68 m vor sich. Unter 0,5 m sieht die
Kamera den Boden gar nicht: Sie schaut waagerecht und sieht vertikal nur ±23,4°, der unterste
Bildrand trifft den Boden bei etwa 0,49 m.

---

## 5. Teil C: Wegsuche über das Skelett (skelett.py)

Funktion `find_way(lf, bird)`: Aus der Draufsicht-Maske wird der Weg vom Roboter bis zur
ersten Kreuzung berechnet, zusammen mit den Ausgängen dieser Kreuzung.

### 5.1 Grundidee: Mittelachse

Legt man in die freie Fläche zwischen den Linien überall den größtmöglichen Kreis, der
gerade an die Linien stößt, bilden die Kreismittelpunkte die **Mittelachse** (das Skelett).

- Auf einer geraden Spur ist das eine Linie genau in der Spurmitte.
- An einer Kreuzung teilt sich das Skelett von selbst in mehrere Äste.

Ein einziges Verfahren liefert also beides: den Fahrweg und die Abzweigungen. Der
Kreisradius an jedem Punkt ist der Abstand zur nächsten Linie und kommt aus der
Distanztransformation `dt`.

### 5.2 Ablauf von `find_way`

**Schritt 1: Wände und freie Fläche**

1. **Closing** der gelben Maske mit einem elliptischen Kern von 0,5 m (`close`): kleine
   Lücken in den Linien werden geschlossen → `walls`.
2. `dt` = Abstand jedes Pixels zur nächsten Wand in Pixeln (= Kreisradius), auf 10 m
   begrenzt.
3. `free` = sichtbar (`valid`) und keine Wand. Was eine erkannte Person verdeckt
   (`hidden`, siehe „Verdeckung durch Personen“ in 6.3), zählt nicht als sichtbar.
4. Nur das zusammenhängende Gebiet behalten, in dem der Roboter steht: das Gebiet des
   freien Pixels in der untersten Zeile, das der Bildmitte am nächsten liegt. Die
   **4er-Nachbarschaft** verhindert, dass die Fläche schräg durch eine dünne Linie
   „durchsickert“. Bereiche hinter einer Linie (z. B. ein Nachbargang) gehören nicht dazu.

**Schritt 2: Skelett** (`skeleton_in_view`)

1. `free` auf halbe Auflösung verkleinern (jedes 2. Pixel, etwa 4× schneller).
2. **Polster und Verlängerung:** Rundherum werden 0,8 m (`extend`) Rand angefügt, die als
   unsichtbar zählen. Die freie Fläche wächst bis zu 0,8 m in alles Unsichtbare hinein: in
   die toten Winkel und über den Bildrand hinaus. Gelbe Linien sind sichtbar und werden
   nicht überdeckt.
   *Grund:* Ohne Verlängerung wäre der Bildrand für das Skelett eine Wand. Wo eine Spur
   aus dem Bild läuft, würde sich das Skelett in die Ecken gabeln und eine Kreuzung
   vortäuschen.
3. **Zhang-Suen-Ausdünnung** (`thin`), siehe 5.3.
4. Polster abschneiden, auf volle Größe hochskalieren, mit `valid` auf den sichtbaren
   Bereich zuschneiden und noch einmal ausdünnen (die Linie ist durch das Hochskalieren 2 px
   breit geworden).

**Schritt 3: Graph** (`graph`), siehe 5.4.

**Schritt 4: Stummel entfernen** (bis zu 3 Durchläufe)

Jede Delle in einer Linie erzeugt im Skelett einen kurzen Ast. Eine Kante mit genau einem
freien Ende wird gelöscht, außer:

- ihr freies Ende liegt höchstens 5 px (`edge_px`) vom unsichtbaren Bereich entfernt (die
  Spur läuft dort nur aus dem Bild), oder
- `has_lane` ist wahr: Auf mindestens 0,25 m (`lane_len`) am Stück ist der Kreisradius
  ≥ 90 % von `min_radius` (0,39 m) und ändert sich höchstens um 0,3 px je px Weg.

*Warum das funktioniert:* In einer Spur bleibt der Radius konstant (halbe Spurbreite). Ein
Stummel läuft in eine Ecke entlang der Winkelhalbierenden, und dort schrumpft der Abstand zu
den Wänden um sin 45° ≈ 0,7 px je px Weg.

**Schritt 5: Graph neu bauen**, diesmal werden Knoten zusammengelegt, die über weniger als
0,3 m (`merge`) verbunden sind.

**Schritt 6: Dem Skelett folgen**

1. **Start:** der Skelettpunkt, der dem Roboter (unten Mitte) am nächsten liegt. Von dort
   geht es zu dem Kantenende, das weiter vorne liegt (kleinere Zeile).
2. An jedem Knoten werden die noch nicht befahrenen Kanten als **Ausgänge** geprüft. Jede
   wird so gedreht, dass sie am Knoten beginnt. Ein Ausgang fällt weg, wenn er
   - kürzer als 0,4 m ist (`exit_len`) und frei endet,
   - mehr als 135° (`max_back`) von der Ankunftsrichtung (letzte 0,5 m) abweicht,
   - einer Linie näher als 0,2 m kommt (`clear_until`, `clear_min`): Er führt durch eine
     Lücke,
   - oder auf eine Linie zeigt (`aims_at_line`): Im Streifen von 0,6 m Länge und 0,3 m
     Breite vor dem Ausgang liegt ein sichtbares gelbes Pixel.

   Die beiden letzten Fälle landen in `rejected` (Debug-Bild).
3. Entscheidung:

   | gültige Ausgänge | Ergebnis |
   |---|---|
   | 0 | Sackgasse, Suche endet |
   | 1 | weiterfahren (Knick oder Knoten mit verworfenen Ästen) |
   | ≥ 2, Kreis ganz sichtbar (`dt ≤ d_unseen + 3`) | **Kreuzung**: `node` und `exits` speichern, Suche endet |
   | ≥ 2, Kreis ragt ins Unsichtbare | Schein-Gabel am Sichtrand oder im toten Winkel: dem geradesten Ast folgen |

4. **Abschluss:** Der ganze Weg wird an der ersten Stelle abgeschnitten, die einer Linie
   näher als 0,2 m kommt. Wurde abgeschnitten, wird die Kreuzung verworfen.

**Rückgabe:**

| Schlüssel | Inhalt |
|---|---|
| `path` | Weg (N, 2) vom Roboter nach vorne, Draufsicht-Pixel |
| `node` | Mittelpunkt der Kreuzung oder `None` |
| `exits` | Ausgänge der Kreuzung, je (M, 2) vom Knoten weg |
| `skel`, `dt`, `free`, `rejected` | für das Debug-Bild |

### 5.3 Zhang-Suen-Ausdünnung (`_thin_lut`, `thin`)

Die Fläche wird wie eine Zwiebel Schicht für Schicht abgetragen, bis nur noch eine 1 px
breite Mittellinie übrig ist.

Die 8 Nachbarn eines Pixels werden im Uhrzeigersinn ab oben nummeriert:

```
p9 p2 p3
p8  P p4
p7 p6 p5
```

Jeder Nachbar ist ein Bit: `code = p2·1 + p3·2 + … + p9·128` (0–255). Ein Pixel darf
gelöscht werden, wenn:

- `2 ≤ n ≤ 6` (n = Anzahl gesetzter Nachbarn): kein Linienende (n = 1) und kein inneres
  Pixel (n ≥ 7),
- `a == 1` (a = Anzahl der Wechsel 0→1 im Kreis): Das Löschen zerreißt die Form nicht,
- Teilschritt 0: `p2·p4·p6 = 0` und `p4·p6·p8 = 0` (Rand unten/rechts),
- Teilschritt 1: `p2·p4·p8 = 0` und `p2·p6·p8 = 0` (Rand oben/links).

Die Entscheidung wird für alle 256 Codes einmal vorberechnet (`_THIN_LUT`). Pro Teilschritt
liefert `cv2.filter2D` mit dem Kern `_THIN_W` den Code für **alle Pixel gleichzeitig**, und
die Tabelle sagt, welche gelöscht werden. Das wiederholt sich, bis sich nichts mehr ändert
(bei einer Spur etwa 20 Durchläufe auf halber Auflösung).

### 5.4 Vom Skelett zum Graph (`graph`)

1. **8er-Ring:** Für jedes Skelettpixel werden die 8 Nachbarn im Kreis abgelaufen
   (`_RING`) und die Wechsel 0→1 gezählt (`cross`). 1 Wechsel = Linienende,
   2 = Linienmitte, **≥ 3 = Verzweigung**. Für alle Pixel gleichzeitig: Das Bild wird
   8-mal verschoben, je einmal pro Richtung.
2. Kreuzungspixel um 1 px erweitern (die Äste sind danach sauber getrennt) und zu
   zusammenhängenden Gruppen zusammenfassen → **Knoten** (Position = Mittelwert).
3. Skelett ohne Knoten → einzelne Wegstücke = **Kanten**. Eine Breitensuche ab einem Ende
   bringt die Punkte in eine Reihenfolge. Nebenbei fallen die Treppenstufen-Pixel schräger
   Linien weg. `a`/`b` = Knoten an den Enden, `None` = freies Ende.
4. **Zusammenlegen** (`merge_px`): Eine 4er-Kreuzung zerfällt beim Ausdünnen oft in zwei
   3er-Knoten mit einem kurzen Stück dazwischen. Solche Knoten werden per Union-Find
   verschmolzen.

### 5.5 Hilfsfunktionen

| Funktion | Aufgabe |
|---|---|
| `_length(pts)` | Weglänge in px |
| `_dir(pts, n_px)` | Richtung vom ersten Punkt zum Punkt `n_px` weiter (Einheitsvektor) |
| `has_lane` | Ist ein Ast ein echtes Spurstück? (5.2, Schritt 4) |
| `clear_until` | Anzahl Punkte vom Anfang, die mindestens `clear_px` von jeder Linie entfernt sind |
| `aims_at_line` | Liegt im Streifen vor dem Weg ein gelbes Pixel? |
| `draw_way` | Debug-Bild: Skelett grau, Weg orange mit Kreisen (cyan) alle 0,5 m, Kreuzung roter Kreis + Kreuz, Ausgänge bunt, verworfene Ausgänge dünn rot |

---

## 6. Teil D: Spurfolge (spur_folgen.py)

### 6.1 Aufbau des Nodes

Zwei Threads (`MultiThreadedExecutor`, zwei getrennte Callback-Gruppen), geschützt durch
einen Lock:

| Thread | Callbacks | Takt |
|---|---|---|
| Bild | `on_mask`, `on_overlay`, `on_detections` | so schnell, wie Masken kommen (nur das neueste Bild) |
| Fahren | `on_odom`, `on_timer`, `on_turn_around` | 20 Hz |

So blockiert die langsame Bildverarbeitung nie das Fahren.

**Pro Maske** (`process_mask`):

1. Maske in die Draufsicht entzerren.
2. `find_way` (Weg, Kreuzung) und `find_wall` (Sackgasse).
3. Weg und Ausgänge über 0,15 m glätten (`smooth_path`, gleitender Mittelwert), weil das
   Skelett pixelig ist.
4. Je nach Zustand `update_wall` / `update_follow` (FOLGEN) oder `refine_junction`
   (KREUZUNG).
5. Debug-Bild `/lane/birdseye` veröffentlichen.

Tritt bei der Bildverarbeitung ein Fehler auf, hält der Roboter an, statt mit einem alten
Befehl weiterzufahren.

**Koordinaten:** Wege werden in **Odometrie-Koordinaten** gespeichert (`to_odom`). Dadurch
bleibt ein gespeicherter Weg am Boden liegen, während der Roboter sich bewegt, auch wenn er
im Bild nicht mehr zu sehen ist. Benutzt wird nur die Radodometrie (`/odom`), nicht die Pose
aus der Simulation.

### 6.2 Zustandsautomat

```
            Kreuzung in 4 von 6 Bildern               Wand bestätigt
 KREUZUNG ◄──────────────────────────── FOLGEN ───────────────────────► WAND
    │                                     ▲  ▲                           │
    │ 0,5 m hinter dem Mittelpunkt        │  │     um 180° gedreht       │
    └─────────────────────────────────────┘  └───────────────────────────┘
```

### 6.3 FOLGEN

**Weg übernehmen** (`update_follow`): Ein neu erkannter Weg ersetzt den gespeicherten nur,
wenn er **mindestens so weit reicht** (Toleranz 0,2 m). So bleibt zum Beispiel eine Kurve
gespeichert, die seitlich aus dem Bild läuft.

**Verdeckung durch Personen** (`occlusion`): Verdeckt ein Mensch ein Stück einer gelben
Linie, fehlt es in der Maske. Die freie Fläche liefe durch die Lücke aus der Spur, und der
Weg mit ihr. Deshalb werden die Boxen von `/person_detector/detections` aus dem Kamerabild
in die Draufsicht projiziert (im Debug-Bild blau getönt, Text „Person verdeckt“). Sie gelten
bis `occl_hold` = 0,5 s nach der letzten Erkennung. Eine Person weit weg verdeckt nur Boden
hinter sich, also außerhalb der Draufsicht.

- `find_way` behandelt die verdeckte Fläche als **nicht gesehen**, wie den Bereich außerhalb
  des Bildes: nicht frei, aber auch keine Wand. Ist er dadurch kürzer als der gespeicherte,
  bleibt der gespeicherte Weg (siehe oben).
- **Weg endet vor der Lücke:** Steht die Person auf einer Linie, fehlt dahinter ein Stück
  Spurrand. Das Skelett rückt dann zur verdeckten Fläche hin, der Weg lief 0,2–0,3 m
  Richtung Linie (nachgestellt mit einer Person auf der linken Linie 1,5–2 m voraus). Deshalb
  endet der Weg dort, wo der Kreis um einen Wegpunkt (Radius bis 2 × `min_radius`)
  verdeckte Fläche berührt, die direkt an die freie Fläche grenzt und keine erkannte Linie
  ist. Kleine Berührstellen (< 0,3 m Randlänge, Box streift eine gesehene Linie) zählen
  nicht. Auf 744 aufgezeichneten Bildern mit Person: Alle 29 Wege, die sich hinter einer Person um mehr
  als 0,15 m verbogen hätten, werden abgeschnitten.
- Als Wand wäre sie falsch: Eine Person mitten auf der Spur teilt sie dann in zwei Äste, das
  sieht aus wie eine Kreuzung, und der Roboter wählt zufällig einen davon.
- `find_wall` vermutet keine Wand, wenn hinter den Linienenden etwas verdeckt ist: Dort
  enden die Linien nur scheinbar.

Geprüft offline auf 744 aufgezeichneten Kamerabildern mit Person (Aufnahmen nicht im
Repository, U-Net und YOLO wie im Betrieb): Der Weg durch die Lücke einer verdeckten
Linie verschwindet; Schein-Kreuzungen gibt es 0 (als Wand: 5).

**Liniengedächtnis** (`LinienGedaechtnis`, `line_hold` = 4 s): Wird die Person nicht
erkannt (keine Box, z.B. halb am Bildrand), hilft die Verdeckung nicht, und der Weg lief
nachgestellt bis 1,3 m durch die Lücke aus der Spur. Linien verschwinden aber nicht von
einem Bild zum nächsten: Die Linienbilder der letzten 4 s (höchstens eines je 0,1 s) werden
per Odometrie in die aktuelle Draufsicht gelegt, und Linienstücke, die jetzt fehlen, werden
ergänzt (im Debug-Bild orange, Text „Linie ergaenzt“). Nur dort, wo im aktuellen Bild auf
0,15 m keine Linie ist, damit ein leicht versetztes altes Bild die echte Linie nicht
verbreitert. Alte Bilder, die um mehr als 0,2 rad gedreht aufgenommen wurden, zählen nicht
(beim Anfahren einer Drehung hinkt die Odometrie dem Bild hinterher, das ergab sonst
Geisterlinien). Grenzen: Gemerkt werden nur wirklich gesehene Linien. Steht eine Person
länger als 4 s unerkannt auf der Linie, ist die Lücke wieder offen, und was hinter ihr nie
zu sehen war, kann das Gedächtnis nicht füllen. `line_hold: 0` schaltet es ab.
Säulen werden nicht gemerkt: Sie sind hoch, und ihre Fläche in der Draufsicht wandert beim
Fahren mit dem Blickwinkel. Gemerkt läge sie quer über freiem Boden und verdeckte z.B. einen
Ausgang der Kreuzung.

**Gespeicherten Weg kürzen** (`trim_path`, `line_clear` = 0,1 m): Bei jedem Bild in FOLGEN
und beim Anfahren einer Wand wird der gespeicherte Weg mit den jetzt sichtbaren Linien
verglichen. Kommt er einer Linie näher als 0,1 m, wird er davor abgeschnitten (Warnung im
Log, im Debug-Bild rot, Text „Weg gekuerzt“). Sonst bliebe ein einmal falsch gespeicherter
Weg (z.B. durch die Lücke hinter einer Person) bestehen: Der richtige neue Weg ist oft kürzer
und gilt deshalb nicht, und der Roboter führe den falschen aus der Spur. `find_way` selbst
hält 0,2 m (`clear_min`) Abstand, ein richtiger Weg wird also nicht gekürzt.

**Plausibilität** (`deviation`), zusätzlich und **nur solange eine erkannte Person einen
Teil der Draufsicht verdeckt** (falls ihre Box die Lücke nicht ganz abdeckt): Weicht der
neue Weg auf den ersten 1,2 m ab dem Roboter (`dev_check_len`) mehr als 0,25 m (`max_dev`)
vom gespeicherten ab, wird er verworfen (Warnung im Log, im Debug-Bild rot, Text „Weg
verworfen“).

- Ohne verdeckende Person ersetzt jeder neue Weg den alten (wie oben). Ein immer aktiver
  Check hielte auch einen falschen oder in der Ferne ungenau gemessenen Weg fest: Richtige
  neue Wege würden verworfen, der Roboter führe den falschen bis zum Ende und bliebe stehen.
- Geprüft wird nur, soweit der gespeicherte Weg noch reicht (minus 0,3 m). Ist er fast
  abgefahren, wird jeder neue Weg übernommen.
- Ohne Personenerkennung (nur `spur_folgen.launch.py`) ist der Check nie aktiv.

**Pure Pursuit** (`follow_path`, 20 Hz):

1. Den nächstgelegenen Wegpunkt suchen, nur vorwärts (höchstens 50 Punkte weiter).
2. Zielpunkt = erster Wegpunkt mindestens 0,8 m (`lookahead`) vom Roboter entfernt.
3. Liegt das Ziel neben oder hinter dem Roboter (`x ≤ 0,05 m`): auf der Stelle drehen.
4. Krümmung `k = 2·y / (x² + y²)` (Kreisbogen durch den Zielpunkt), tiefpassgefiltert mit
   `smoothing = 0,6` gegen Zittern.
5. Geschwindigkeit:
   - `v = v_max / (1 + slowdown·|k|)`: langsamer in Kurven
   - `v ≤ √(2·acc·Reststrecke)`: weich zum Wegende bremsen (mindestens 0,05 m/s)
   - Änderung pro Takt höchstens `acc · 0,05 s` (Beschleunigung begrenzt)
6. Befehl: `v` und `ω = v·k`, `ω` begrenzt auf `w_max`.

Am Wegende (Sackgasse, nichts mehr zu sehen) hält der Roboter. Kommt länger als 0,7 s
(`lost_timeout`) keine Maske, hält er ebenfalls.

### 6.4 KREUZUNG

**Bestätigen** (`confirmed`): Ein einzelnes Bild reicht nicht.

- Die Kreuzung muss in mindestens **4 der letzten 6** Bilder (`confirm`, `confirm_window`)
  an derselben Stelle gesehen werden (< 0,5 m Abstand in Odometrie-Koordinaten).
- Ein Ausgang bleibt nur, wenn er in mindestens **2/3** dieser Bilder in dieselbe Richtung
  zeigt (< 30°). So fallen Ausgänge durch Lücken in einer Linie weg.
- Es müssen mindestens 2 Ausgänge übrig bleiben.
- Kreuzungen im Umkreis von 0,8 m um eine erledigte Kreuzung (`visited`) werden ignoriert,
  bis der Roboter seitdem 1,5 m gefahren ist (`revisit_dist`). Kommt er danach zurück
  (z.B. nach einer Sackgasse), wird dort neu gewählt. Solange eine Wand vermutet wird, werden
  keine Kreuzungen gespeichert.

**Speichern** (`store_junction`): Mittelpunkt und Ausgänge in Odometrie-Koordinaten.
Ab jetzt werden neu erkannte Wege verworfen.

**Nachführen** (`refine_junction`): Gespeichert wird eine Kreuzung oft, bevor alle Linien
dahinter im Bild sind; ein Ausgang kann dann falsch sein oder fehlen. Beim Anfahren wird
deshalb weiter abgeglichen:

- Lage des Mittelpunkts und Verlauf der Ausgänge werden aus der Nähe genauer nachgeführt
  (nächste Richtung, < 60°), solange er noch mindestens 0,8 m voraus liegt.
- Ein neuer Ausgang kommt dazu, wenn er wie beim Speichern bestätigt ist (4 von 6 Bildern).
- Ein Ausgang, der in 3 Bildern in Folge über eine sichtbare Linie führt, fällt weg. Bleibt
  keiner übrig oder liegt eine Linie vor dem Mittelpunkt, wird die Kreuzung verworfen
  (→ FOLGEN).

Auch in KREUZUNG wird der gespeicherte Weg vor einer sichtbaren Linie gekürzt (`trim_path`).

**Fahren** (`drive_junction`), in Phasen:

1. **anfahren:** dem Weg zum Mittelpunkt folgen.
2. 0,5 m vor dem Mittelpunkt (`choose_dist`): einen Ausgang **zufällig wählen**, gleich
   verteilt (bei 2 Ausgängen also 50/50). Mit `seed ≥ 0` reproduzierbar.
3. Je nach Winkel des Ausgangs zur Fahrtrichtung:
   - **bis 100°** (`turn_in_place`): Rest des Wegs + Ausgang werden zu einem Weg verbunden,
     der Roboter fährt **im Bogen** hinein (Phase *ausfahren*).
   - **spitzer:** bis zum Mittelpunkt fahren (*mitte*), dort auf der Stelle in Richtung des
     Ausgangs drehen (*drehen*), dann *ausfahren*.
4. **ausfahren:** 0,5 m hinter dem Mittelpunkt (`exit_drive`) ist die Kreuzung erledigt
   (`visited`), zurück zu FOLGEN.

### 6.5 WAND (Sackgasse)

**Erkennen** (`find_wall`), pro Bild:

1. Links und rechts der Mitte (je 1,3 m, `wall_width`) wird die Linie vom Roboter aus nach
   vorne verfolgt. Lücken unter 0,3 m werden überbrückt, die Linie muss mindestens 0,2 m
   lang sein.
2. Wand vermutet, wenn beide Linien **auf gleicher Höhe enden** (< 0,3 m Versatz,
   `wall_tol`) und dahinter auf 2 m (`wall_look`) **keine Linie** zu sehen ist. Dafür
   müssen mindestens 0,4 m dahinter sichtbar sein, und zwar zu mindestens 80 %, und nichts
   davon darf von einer Person verdeckt sein.

Bei Kreuzungen und Kurven kommt hinter den Enden wieder eine Linie, deshalb lösen sie das
nicht aus.

**Bestätigen** (`update_wall`): Die vermutete Wand wird in Odometrie-Koordinaten gespeichert.
Taucht hinter den Enden doch eine Linie auf, wird sie verworfen. Bestätigt ist sie, wenn
mindestens 1 s (`wall_time`) vergangen ist und der ganze Bereich dahinter gesehen wurde.
Steht der Roboter dabei mindestens `wall_time` still (z. B. vor einer Querlinie), reicht der
sichtbare Teil.

**Fahren** (`store_wall`, `drive_wall`):

1. Weg bis 0,3 m (`wall_stop`) vor den Linienenden kürzen und zu Ende fahren.
2. Auf der Stelle um 180° drehen.
3. Zurück zu FOLGEN mit leerem Weg; der nächste erkannte Weg wird übernommen.

### 6.6 Debug-Bild `/lane/birdseye`

Draufsicht des Overlays, Unsichtbares abgedunkelt, darüber:

| Element | Bedeutung |
|---|---|
| grau | Skelett |
| orange + cyan Kreise | erkannter Weg mit Kreisradius alle 0,5 m |
| roter Kreis + Kreuz, bunte Linien | erkannte Kreuzung und ihre Ausgänge |
| dünn rot | verworfene Ausgänge |
| weiß | gespeicherter Weg (Odometrie) |
| magenta | gespeicherte Kreuzung, gewählter Ausgang dick |
| rote Linien + Rechteck | in diesem Bild erkannte Wand und Prüfbereich dahinter |
| rotes schräges Kreuz | vermutete/gespeicherte Wand |
| Text oben links | Zustand, Phase, gewählter Ausgang, Wand-Zeit |

---

## 7. Starten

```bash
# Simulation
ros2 launch warehouse_world warehouse_with_turtlebot.launch.py

# Linienerkennung + Spurfolge (in einem zweiten Terminal)
ros2 launch yellow_line_unet spur_folgen.launch.py
ros2 launch yellow_line_unet spur_folgen.launch.py drive:=false              # nur anschauen
ros2 launch yellow_line_unet spur_folgen.launch.py seed:=42 v_max:=0.15
ros2 launch yellow_line_unet spur_folgen.launch.py spawn_x:=2.0 spawn_y:=-3.0 spawn_yaw:=1.57
ros2 launch yellow_line_unet spur_folgen.launch.py --show-args               # alle Parameter

# Einzelne Nodes
ros2 run yellow_line_unet detect
ros2 run yellow_line_unet spur_folgen --ros-args -p drive:=false
```

Achtung: Diese Spurfolge allein hält **nicht** für Personen an. Für das Gesamtsystem mit
Personenerkennung siehe `dl_autonomous_driving`.

**Startpunkt:** Sind `spawn_x` und `spawn_y` gesetzt, versetzt der Launch den Roboter zuerst
über den Gazebo-Service `/world/<world_name>/set_pose` und startet die Nodes erst danach.
Sonst würde `spur_folgen` einen Weg vom alten Ort speichern.

## 8. Parameter

Alle Parameter sind in [launch/spur_folgen.launch.py](launch/spur_folgen.launch.py) mit
Beschreibung aufgeführt. Wird dort ein Standardwert geändert, gilt der Wert aus dem Launch.

**detect**

| Parameter | Standard | Bedeutung |
|---|---|---|
| `threshold` | 0.5 | ab dieser Wahrscheinlichkeit zählt ein Pixel als Linie/Säule |
| `pfeiler` | true | Säulen als Linie ausgeben |
| `image_topic`, `camera_info_topic` | `/camera/...` | Eingänge |
| `model_path` | Quellordner, sonst `share/` | Modell |

**spur_folgen: Kamera und Draufsicht**

| Parameter | Standard | Bedeutung |
|---|---|---|
| `cam_height` | 0.21 m | Kamerahöhe über dem Boden |
| `cam_pitch` | 0.0 rad | Neigung nach unten |
| `hfov` | 1.0472 rad (60°) | horizontaler Öffnungswinkel |
| `x_min`, `x_max` | 0.5 / 3.0 m | Draufsicht nach vorne |
| `y_range` | 1.5 m | Draufsicht je Seite |
| `px_per_m` | 100 | Auflösung |
| `cam_x` | 0.08 m | Kamera vor `base_link` |
| `min_radius` | 0.39 m | halbe Mindest-Spurbreite (für `has_lane`) |

**spur_folgen: Fahren**

| Parameter | Standard | Bedeutung |
|---|---|---|
| `drive` | true | false: kein `/cmd_vel`, nur Debug-Bild |
| `v_max` | 0.22 m/s | Höchstgeschwindigkeit (Burger max. 0.22) |
| `w_max` | 1.5 rad/s | maximale Drehrate |
| `w_turn` | 0.8 rad/s | Drehrate beim Drehen auf der Stelle |
| `lookahead` | 0.8 m | Pure-Pursuit-Vorausschau |
| `slowdown` | 0.5 | je größer, desto langsamer in Kurven |
| `smoothing` | 0.6 | Krümmungsfilter (0 = aus) |
| `acc` | 0.5 m/s² | maximale Beschleunigung/Bremsung |
| `smooth_path` | 0.15 m | Weg über so viele Meter glätten |
| `lost_timeout` | 0.7 s | so lange ohne Maske → anhalten |
| `max_dev` | 0.25 m | neuer Weg weicht mehr vom gespeicherten ab → verwerfen |
| `dev_check_len` | 1.2 m | Abweichung auf so vielen Metern ab dem Roboter prüfen |
| `occl_hold` | 0.5 s | Box einer Person so lange (nach der letzten Erkennung) als verdeckt behandeln |
| `line_hold` | 4.0 s | Linien so lange merken und Lücken damit füllen (Person nicht erkannt); 0 = aus |
| `line_clear` | 0.1 m | gespeicherter Weg näher an einer sichtbaren Linie → davor kürzen |
| `detections_topic` | `/person_detector/detections` | Personen-Erkennungen für die Verdeckung |

**spur_folgen: Kreuzung**

| Parameter | Standard | Bedeutung |
|---|---|---|
| `confirm` / `confirm_window` | 4 / 6 | Kreuzung in 4 der letzten 6 Bilder → bestätigt |
| `choose_dist` | 0.5 m | so weit vor dem Mittelpunkt wählen |
| `exit_drive` | 0.5 m | so weit hinter dem Mittelpunkt wieder FOLGEN |
| `turn_in_place` | 100° | Ausgang spitzer → anhalten und drehen |
| `revisit_dist` | 1.5 m | erledigte Kreuzung erst nach so viel Fahrt wieder beachten |
| `seed` | -1 | < 0 zufällig, sonst reproduzierbar |

**spur_folgen: Wand**

| Parameter | Standard | Bedeutung |
|---|---|---|
| `wall` | true | Wand-Erkennung an/aus |
| `wall_width` | 1.3 m | Linien je so weit links/rechts suchen |
| `wall_tol` | 0.3 m | Linienenden höchstens so weit versetzt |
| `wall_look` | 2.0 m | dahinter so weit keine Linie |
| `wall_time` | 1.0 s | mindestens so lange vermuten |
| `wall_stop` | 0.3 m | so weit vor den Linienenden drehen |
| `end_turn_time` | 3.0 s | so lange am Wegende ohne neuen Weg stehen, dann um 180° drehen; 0 = aus |

**Wegsuche (`find_way`, fest im Code):** `close` 0,5 m, `lane_len` 0,25 m, `exit_len`
0,4 m, `merge` 0,3 m, `max_back` 135°, `edge_px` 5 px, `extend` 0,8 m, `clear_min` 0,2 m,
`aim_len` 0,6 m, `aim_half` 0,15 m (Bedeutung siehe Abschnitt 5.2).

## 9. Topics

| Topic | Typ | Richtung | Node |
|---|---|---|---|
| `/camera/image_raw` | `sensor_msgs/Image` | ein | detect, collect |
| `/camera/camera_info` | `sensor_msgs/CameraInfo` | ein | detect |
| `/yellow_lines/mask` | `sensor_msgs/Image` (mono8) | aus → ein | detect → spur_folgen |
| `/yellow_lines/overlay` | `sensor_msgs/Image` (bgr8) | aus → ein | detect → spur_folgen |
| `/yellow_lines/camera_info` | `sensor_msgs/CameraInfo` | aus | detect |
| `/odom` | `nav_msgs/Odometry` | ein | spur_folgen |
| `/person_detector/detections` | `vision_msgs/Detection2DArray` | ein | spur_folgen (Verdeckung durch Personen) |
| `/person_stop/turn_around` | `std_msgs/Bool` | ein | spur_folgen (umdrehen) |
| `/cmd_vel` | `geometry_msgs/TwistStamped` | aus | spur_folgen |
| `/lane/birdseye` | `sensor_msgs/Image` (bgr8) | aus | spur_folgen |
| `/lane/path` | `nav_msgs/Path` (`odom`) | aus | spur_folgen |

## 10. Grenzen

- **Nur Simulation getestet.** Die HSV-Labels und das Training beruhen auf Gazebo-Bildern.
- **Viele Regeln mit festen Werten** in `find_way`. Jede behebt einen beobachteten Fehler
  (Kommentare im Code), zusammen sind sie aber schwer zu überblicken.
- **Odometrie driftet.** Gespeicherte Wege, Kreuzungen und `visited` liegen in
  Odometrie-Koordinaten. Nach langer Fahrt können erledigte Kreuzungen an der falschen Stelle
  liegen.
- **Die Spurbreite wird angenommen** (`min_radius` 0,39 m). Deutlich schmalere Spuren
  würden als Stummel entfernt.
- **Kamera waagerecht angenommen** (`cam_pitch = 0`). `dl_autonomous_driving` rechnet für
  die Entfernung zu Personen mit −0,0124 rad, weil der Burger leicht nach hinten geneigt
  steht. In der Draufsicht wird das bisher nicht berücksichtigt.
