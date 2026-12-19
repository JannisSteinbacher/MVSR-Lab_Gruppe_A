# dl_autonomous_driving – Personen erkennen und rechtzeitig anhalten

Dieses Paket verbindet die Spurfolge aus `yellow_line_unet` mit einer kamerabasierten
Personenerkennung. Der Roboter folgt der Spur, erkennt die laufenden Personen, sagt voraus,
wohin sie gehen, und hält an, **bevor** eine Person seinen Weg kreuzt. Danach fährt er von
selbst weiter. An der Treppe gibt es einen Sonderfall: Dort wartet der Roboter vor der Linie
der querenden Person, bis diese an der Treppe angekommen ist.

Diese README beschreibt die komplette Logik. Installation und Gesamtüberblick stehen in der
[Haupt-README](../README.md).

## Inhalt

1. [Überblick](#1-überblick)
2. [Dateien](#2-dateien)
3. [person_detector: Personen finden und Entfernung schätzen](#3-person_detector-personen-finden-und-entfernung-schätzen)
4. [person_stop: anhalten, bevor eine Person den Weg kreuzt](#4-person_stop-anhalten-bevor-eine-person-den-weg-kreuzt)
5. [Sonderfall Treppe](#5-sonderfall-treppe)
6. [Statusbild](#6-statusbild)
7. [Starten](#7-starten)
8. [Parameter](#8-parameter)
9. [Topics](#9-topics)
10. [Modelle](#10-modelle)
11. [Tests](#11-tests)
12. [Grenzen](#12-grenzen)

---

## 1. Überblick

```
                      /camera/image_raw, /camera/camera_info
        ┌──────────────────────┼─────────────────────────────┐
        ▼                      ▼                             ▼
 yellow_line_unet/detect   person_detector (YOLO11s)    person_at_stairs (YOLO11s Treppe)
        │ /yellow_lines/mask   │ /person_detector/detections   ▲      │ at_stairs,
        │                      │ (Bodenposition je Person)     │      │ stairs_visible
        ▼                      ├───────────────────────────────┘      │
 yellow_line_unet/spur_folgen  │      (Masken + Personenboxen)        │
        │ /cmd_vel_lane,       ▼                                      │
        │ /lane/path                                                  │
        └──────────────► person_stop ◄────────────────────────────────┘
                         1. Bodenposition → Odometrie-Koordinaten (Pose zum Bildzeitpunkt)
          /odom ───────► 2. Kalman-Tracking je Person (auch außerhalb des Bildes)
                         3. Vorhersage → Konflikt im kurzen Not-Stopp-Korridor?
                         4. STOP mit Hysterese, Sonderfall Treppe
                         5. Geschwindigkeit planen (ST-Diagramm, gelernte Querungen)
                               │ /cmd_vel
                               ▼
                         TurtleBot3 in Gazebo
```

**Grundprinzip:** `person_stop` sitzt zwischen Spurfolge und Roboter. Die Spurfolge
entscheidet, **wohin** gefahren wird, `person_stop` entscheidet, **wie schnell**: durch
Geschwindigkeitsplanung entlang des Wegs der Spurfolge (`/lane/path`) in Ort und Zeit, dazu
gelernte Querungspunkte (4.9, 4.10). Ein kurzer Korridor direkt vor dem Roboter hält ihn
sofort an, falls der Planer etwas übersieht (4.6, 4.7). Den früheren Modus `stop` (nur
STOP/DRIVE mit langem Korridor) gibt es nicht mehr.

Für Fahrentscheidungen werden nur die Kamera und die Radodometrie (`/odom`) benutzt, nicht
die Pose aus der Simulation.

## 2. Dateien

| Datei | Aufgabe |
|---|---|
| [person_detector_node.py](dl_autonomous_driving/person_detector_node.py) | Node `person_detector`: Kamerabild → Personenboxen + Bodenposition |
| [yolo_person_detector.py](dl_autonomous_driving/yolo_person_detector.py) | YOLO-Hülle, nur Klasse „person“ |
| [ground_projection.py](dl_autonomous_driving/ground_projection.py) | Pixel → Punkt auf dem Boden (Lochkamera, Neigung ausgeglichen) |
| [person_stop_node.py](dl_autonomous_driving/person_stop_node.py) | Node `person_stop`: Befehl durchreichen oder anhalten |
| [odometry.py](dl_autonomous_driving/odometry.py) | `Pose2D`, Puffer für Posen zu vergangenen Zeitpunkten |
| [camera_model.py](dl_autonomous_driving/camera_model.py) | Detektion → Bodenposition + Unsicherheit, Sichtfeld |
| [person_tracker.py](dl_autonomous_driving/person_tracker.py) | Kalman-Tracking der Personen |
| [corridor.py](dl_autonomous_driving/corridor.py) | Not-Stopp-Korridor, Vorhersage, Konfliktprüfung |
| [stop_logic.py](dl_autonomous_driving/stop_logic.py) | STOP/DRIVE mit Hysterese und Ausfallsicherung |
| [st_planner.py](dl_autonomous_driving/st_planner.py) | Geschwindigkeitsplanung in Ort und Zeit |
| [map_of_dynamics.py](dl_autonomous_driving/map_of_dynamics.py) | gelernte Laufwege, Querungspunkte und Takt der Personen |
| [stairs_crossing.py](dl_autonomous_driving/stairs_crossing.py) | Zustandsautomat Treppe (in `person_stop`) |
| [person_at_stairs.py](dl_autonomous_driving/person_at_stairs.py) | Bildlogik: Ist die Person an der Treppe? |
| [person_at_stairs_node.py](dl_autonomous_driving/person_at_stairs_node.py) | Node `person_at_stairs`: Treppen-YOLO + Bildlogik |
| [visualization.py](dl_autonomous_driving/visualization.py) | Debug-Bilder, STOP/DRIVE-Anzeige, Vogelperspektive |
| `config/*.yaml` | Parameter **mit Begründung** jedes Werts |
| `launch/*.launch.py` | Gesamtsystem und Personenerkennung allein |
| `models/` | YOLO-Gewichte (Abschnitt 10) |
| `test/` | Unit-Tests, flake8, pep257 |

Die Logik steckt in reinen Python-Modulen ohne ROS (Tracker, Korridor, Stop-Logik, Treppe).
Die Nodes verbinden sie nur mit den Topics. Dadurch lässt sich alles ohne Simulation testen.

---

## 3. person_detector: Personen finden und Entfernung schätzen

### 3.1 Erkennung

- **YOLO11s**, auf COCO vortrainiert, nur die Klasse „person“ (Index 0). Beim Laden wird
  geprüft, dass das Modell diese Klasse hat.
- Konfidenz ≥ 0,4, NMS-IoU 0,5, Eingangsgröße 640 (= Kamerabreite, keine Verkleinerung).
- **Nur das neueste Bild** wird verarbeitet (QoS: Best Effort, Tiefe 1). Ist die Erkennung
  langsamer als die Kamera, werden alte Bilder verworfen, statt sich anzustauen.
- **Warm-up:** Beim Start läuft eine Erkennung auf einem schwarzen Bild, damit das erste
  echte Bild nicht durch die CUDA-Initialisierung verzögert wird.

### 3.2 Entfernung über die Bodenebene (`ground_projection.py`)

Die Kamera sitzt in fester Höhe über einem ebenen Boden. Jeder Pixel unterhalb des Horizonts
entspricht deshalb genau einem Punkt auf dem Boden. Die **Unterkante der Box** (Mitte unten)
ist dort, wo die Füße den Boden berühren.

Für Pixel `(u, v)`:

```
a = (u − cx) / fx                         Sehstrahl (a, b, 1) im Kamerasystem
b = (v − cy) / fy                         (x rechts, y unten, z vorne)

y_level = b·cos θ + sin θ                 Strahl in ein waagerechtes System drehen
z_level = cos θ − b·sin θ                 (θ = Neigung, positiv = nach unten)

s = h / y_level                           so skalieren, dass er genau h tiefer liegt
z_vorne = s·z_level,  x_rechts = s·a
```

Für `θ = 0` ergibt das die bekannte Formel `z = fy·h / (v − cy)`.

**Neigung ausgleichen:** Der Burger steht auf seiner Stützkugel leicht nach hinten gekippt,
Gazebo meldet −0,0124 rad (0,71°, Nase oben). Dadurch liegt der Horizont etwa 7 px tiefer.
Ohne Ausgleich wären die Entfernungen 30–40 % zu kurz, weil nahe am Horizont wenige Pixel
viele Meter ausmachen.

**Sonderfälle:**

- Pixel am oder über dem Horizont (weniger als 1 Zeile darunter) treffen den Boden nicht →
  `NaN`.
- Berührt die Box den unteren Bildrand, sind die Füße nicht im Bild. Die Entfernung ist dann
  eine **Obergrenze** (nächster sichtbarer Bodenpunkt: etwa 0,50 m). Im Debug-Bild steht
  dann `<` vor der Zahl.

### 3.3 Ausgabe

`/person_detector/detections` (`vision_msgs/Detection2DArray`), Header = Header des
Kamerabilds. Pro Person:

| Feld | Inhalt |
|---|---|
| `bbox` | Mittelpunkt und Größe in Pixeln |
| `results[0].hypothesis` | `class_id = 'person'`, Konfidenz |
| `results[0].pose.pose.position` | Bodenpunkt relativ zur Kamera: `x` rechts, `y` = Kamerahöhe, `z` vorne (m). `NaN`, wenn nicht projizierbar oder noch keine CameraInfo |

`/person_detector/debug_image` zeigt Boxen, Fußpunkte, Entfernung, Horizont und
Rechenzeit. Es wird nur berechnet, wenn jemand das Topic abonniert. Alle 5 s wird die
Bildrate und die mittlere Rechenzeit geloggt.

---

## 4. person_stop: anhalten, bevor eine Person den Weg kreuzt

### 4.1 Das Problem

- Die Personen sind bis zu **6-mal schneller** als der Roboter (1,35 m/s gegen 0,22 m/s).
- Die Kamera sieht nur **60°**. Bei 1 m Abstand deckt sie seitlich nur ±0,58 m ab. Eine
  querende Person taucht deshalb oft erst auf, wenn sie schon nah ist.
- Das Bremsen ist nicht das Problem (etwa 5 cm bei 0,5 m/s²). Der Roboter muss anhalten,
  **bevor** die Person seinen Weg erreicht. Dafür muss er wissen, wohin Personen gehen, und
  sie sich merken, nachdem sie das Bild verlassen haben.

### 4.2 Ablauf

```
Detektion (Kamerasystem)
   │  Odometrie-Pose zum Zeitpunkt des Bildes (odometry.py)
   ▼
Bodenposition + Kovarianz im Odometrie-System (camera_model.py)
   │
   ▼
Kalman-Tracker: Position + Geschwindigkeit je Person (person_tracker.py)
   │  Personen außerhalb des Bildes werden weiter vorhergesagt
   ▼
Vorhersage über 0,8 s, Prüfung gegen den Not-Stopp-Korridor (corridor.py)
   │
   ▼
Hysterese + Ausfallsicherung (stop_logic.py) ──► STOP, sonst Planer (st_planner.py)
```

### 4.3 Pose zum Bildzeitpunkt (`odometry.py`)

Eine Detektion gehört zu einem Kamerabild, das beim Eintreffen schon einige 100 ms alt sein
kann. In der Zeit hat sich der Roboter bewegt. `OdometryBuffer` speichert die Posen der
letzten 2 s und **interpoliert** die Pose genau zum Zeitstempel des Bildes (Position linear,
Winkel über den kürzeren Weg). Springt die Zeit zurück (Simulation zurückgesetzt), wird der
Puffer geleert.

### 4.4 Bodenposition und Unsicherheit (`camera_model.py`)

`measurement()` rechnet den Bodenpunkt in das **Odometrie-System** um:
`pose.to_world(camera_x + z_vorne, −x_rechts)` mit `camera_x = 0,08 m`.

*Warum ein weltfestes System:* Im Kamerasystem würde eine stehende Person scheinbar schnell
laufen, sobald der Roboter sich dreht.

Die **Messunsicherheit** wächst mit der Entfernung `z`:

| Richtung | Standardabweichung | Grund |
|---|---|---|
| nach vorne | `0,05 + 0,03·z²` | Nahe am Horizont deckt ein Pixel viel Boden ab: 2 px Fehler ≈ 0,03 m·z² |
| seitlich | `0,05 + 0,02·z` | wächst nur linear |

`is_visible()` sagt, ob an einer Position eine Person erkannt **werden müsste**:
zwischen 0,3 m (`near_limit`, näher sind nur die Beine im Bild) und 8 m (`max_range`,
weiter ist die Person zu klein) und innerhalb von 90 % des Sichtfelds (`edge_factor`, am
Rand werden Personen oft abgeschnitten und übersehen). Das Sichtfeld kommt aus der
CameraInfo (`tan_half_fov = cx / fx`).

### 4.5 Tracking (`person_tracker.py`)

Pro Person ein **Kalman-Filter mit konstanter Geschwindigkeit**. Zustand
`[x, y, vx, vy]` im Odometrie-System, gemessen wird nur die Position.

- **Prozessrauschen:** Modell „weißes Rauschen der Beschleunigung“ mit
  `process_noise = 1,0 m²/s³`. Die Personen gehen zwischen Wegpunkten gleichmäßig und
  drehen an den Wegpunkten schnell um. Mit 1,0 kann sich die Geschwindigkeit in etwa 1 s um
  etwa 1 m/s ändern.
- **Neuer Track:** Position aus der Messung, Geschwindigkeit 0 mit Unsicherheit 1,5 m/s
  (deckt die schnellste Person ab).

Pro Detektionsnachricht:

1. Alle Tracks auf den Bildzeitpunkt vorhersagen.
2. **Zuordnung** Detektion ↔ Track über die **Mahalanobis-Distanz**. Nur Paare innerhalb
   des 99-%-Chi-Quadrat-Tors (9,21 bei 2 Freiheitsgraden) kommen in Frage. Danach gierig
   zuordnen, das nächste Paar zuerst. Bei wenigen Personen reicht das.
3. Zugeordnete Tracks mit ihrer Messung korrigieren (Kalman-Update).
4. Tracks ohne Detektion:
   - **noch nicht bestätigt** (weniger als 3 Detektionen): sofort löschen. Eine einzelne
     Fehldetektion kann den Roboter so nicht sekundenlang blockieren.
   - **bestätigt, Position im Sichtfeld:** Die Person hätte gesehen werden müssen →
     Fehlschlag zählen, nach 3 Fehlschlägen in Folge löschen.
   - **bestätigt, Position außerhalb des Sichtfelds** (neben dem Roboter oder unterhalb
     des Bildes): **3 s weiter vorhersagen** (`coast_time`), statt zu löschen. Die Person
     ist ja noch da.
5. Für jede nicht zugeordnete Detektion einen neuen Track anlegen.

### 4.6 Not-Stopp-Korridor (`corridor.py`)

Der Korridor ist die Fläche, über die der Roboter sofort fährt. Er ist das Sicherheitsnetz
unter dem Planer (4.9):

- **Mittellinie:** die ersten 0,6 m (`length`) des geplanten Wegs `/lane/path`. Ohne
  aktuellen Weg ein Kreisbogen ab `base_link`, gekrümmt wie der aktuelle Befehl der
  Spurfolge (`Krümmung = ω / v`); unter 0,02 m/s (Drehen auf der Stelle) gerade, engster
  Radius 0,3 m.
- **Breite:** ±0,45 m (`half_width`) = halbe Roboterbreite 0,09 + Personenradius 0,25 +
  0,11 Reserve. Etwas breiter als die halbe Spur (0,39 m): Eine Person direkt neben der
  Spur blockiert nicht, eine auf der Spur schon.

Der Korridor ist fest und nicht zeitlich mit der Fahrt abgeglichen. Das ist bewusst
vorsichtig: Eine Person, die **irgendwo** im Korridor innerhalb des Horizonts auftaucht,
blockiert, auch wenn der Roboter vorher oder nachher vorbeikäme.

**Prüfung** (`check_tracks`): Jeder Track wird in Schritten von 0,1 s über 0,8 s
(`horizon`) vorhergesagt. Ein Schritt ist ein **Konflikt**, wenn die vorhergesagte Position
näher an der Mittellinie liegt als

```
half_width + min(1·σ, 0,3 m)
```

σ ist die Standardabweichung der Position in der ungünstigsten Richtung (größter Eigenwert
der Kovarianz). Unsichere Tracks (neu oder außer Sicht) bekommen so mehr Abstand, aber
höchstens 0,3 m, sonst würde jeder blockieren.

**Umkehr-Hypothese für Personen außer Sicht:** Für Tracks, die gerade nicht gesehen werden,
wird zusätzlich angenommen, dass die Person **jetzt umdreht** und mit gleicher Geschwindigkeit
zurückkommt. Solange eine Person sichtbar ist, bemerkt der Filter eine Umkehr selbst. Außer
Sicht nicht, und die Personen in der Halle drehen am Ende ihres Wegs um. Ohne diese Annahme
würde der Roboter weiterfahren, sobald die Person das Bild verlassen hat, und bei jedem
Durchgang ein Stück näher an ihre Linie kriechen.

Ausnahme: Kennt die Map of Dynamics für eine gelernte Querung, wann die Person zurück ist
(gelernte Rückkehrzeit, Pause), und läuft eine Person außer Sicht auf der Linie durch diese
Querung von ihr weg (`leaving_crossing`, höchstens 0,75 m neben der Linie), gilt für sie die
Umkehr-Annahme nicht, weder im Planer noch im Not-Stopp-Korridor. Die Sperre der Querung ab
der erwarteten Rückkehr deckt das ab. Grund: Vor der Linie sieht die Kamera nur ±0,25 m davon,
die Person ist gleich nach dem Durchgang außer Sicht. Die Annahme sperrte dann 3 s lang den
Weg, obwohl die Person laut Karte erst nach 6–8 s zurückkommt. Mitgeschnitten in der
Simulation: Der Roboter verpasste so das lange Fenster, kroch im kurzen Fenster an die
Querung heran, die Person lief zweimal 0,6 m vor ihm vorbei, erst im nächsten Takt querte er.
Im Status steht dann `no turn-around: <Track-IDs>`.

Eine solche Person wird außerdem ab ihrer letzten Messung mit der gelernten Geschwindigkeit
der Querung entlang der Linie von ihr weg vorhergesagt (`walk_away_state`), nicht mit der
Schätzung des Trackers. Der sieht sie vor der Linie nur 0,3–0,5 s und schätzt oft nur die
halbe Geschwindigkeit (mitgeschnitten: 0,71 statt 1,35 m/s). So langsam vorhergesagt, blieb
sie im Not-Stopp-Korridor 0,4 s länger, als sie wirklich darin war, und der Roboter fuhr so
viel später los.

**Annäherungs-Hypothese für neue Personen:** Die Geschwindigkeit eines neuen Tracks ist erst
nach 3–4 Detektionen (~0,5 s) bekannt. Bis dahin sagt der Filter voraus, dass die Person
stehen bleibt. Kommt sie hinter einer Ecke hervor, ist sie in dieser Zeit schon ~0,7 m weit
und meist auf der Spur, der Roboter hält dann zu spät oder gar nicht. Deshalb wird für
sichtbare Tracks mit unbekannter Geschwindigkeit (`velocity_unknown`: weniger als
`unknown_hits` = 4 Detektionen oder Geschwindigkeits-σ über `unknown_speed_sigma` = 0,7 m/s)
zusätzlich angenommen, dass die Person mit `approach_speed` = 1,35 m/s **geradewegs auf den
nächsten Punkt des Wegs zuläuft**. Not-Stopp und Planer reagieren so schon bei der ersten
Detektion. `approach_speed: 0` schaltet die Hypothese ab.

Die Annahme gilt nur in den ersten `unknown_time` = 0,5 s nach der ersten Detektion. In großer
Entfernung wird die Geschwindigkeit nie genau (σ ≈ 0,8 m/s bei 5,5 m, weil die Position dort
nach vorne ≈ 1 m streut). Ohne die Zeitgrenze hat eine Person, die 5,5 m vor dem Roboter auf
ihrer Linie hin und her läuft, ihn blockiert, solange sie im Bild war: Vor einer Kreuzung ist
der Spurpfad nur 0,9 m lang, die Annahme sperrte ihn ab 3,1 s ganz, und selbst Stehenbleiben
war „nicht frei“. Nach 0,5 s gilt die Vorhersage aus der gemessenen Geschwindigkeit. Kommt
jemand wirklich näher, wird die Messung schnell genau (0,3 m bei 3 m).

**Begründung der Zahlen** (aus `person_stop.yaml`):

- Horizont 0,8 s: Von Bild bis Befehl vergehen etwa 0,2 s, Bremsen dauert 0,45 s, zusammen
  0,65 s. Weiter vorausschauen muss der Not-Stopp nicht, das macht der Planer (4 s).
- Schritt 0,1 s: Die Person bewegt sich pro Schritt 0,135 m, deutlich weniger als die
  Korridorbreite, es wird also kein Durchgang übersprungen.
- Länge 0,6 m: In 0,8 s fährt der Roboter 0,18 m, dazu 0,05 m Bremsweg plus Reserve.

### 4.7 Entscheidung (`stop_logic.py`)

| Lage | Entscheidung | Grund im Statusbild |
|---|---|---|
| seit 3 s keine Detektionsnachricht (auch beim Start) | STOP | `no detector data` |
| Konflikt im Korridor | STOP | `person in path` / `person crossing in X s` / `… (out of view)` |
| Konflikt vor weniger als 0,5 s beendet | STOP | `path clearing` |
| sonst | Planer entscheidet (4.9) | `path clear` bzw. geplante Geschwindigkeit |

- **Hysterese** (`release_delay = 0,5 s`): verhindert Stop-and-go, wenn eine Vorhersage am
  Korridorrand flackert.
- **Ausfallsicherung** (`detection_timeout = 3 s`): Ohne Detektionen kann niemand gesehen
  werden. Der Wert liegt deutlich über den Pausen, die Gazebo manchmal bei Kamerabildern
  macht (über 1 s). Personen, die sich während so einer Pause bewegen, sind über die
  Vorhersage abgedeckt. Pausen über 0,5 s werden geloggt.

### 4.8 Befehle

- `person_stop` sendet jeden Steuertakt (20 Hz) selbst einen Befehl auf `/cmd_vel`: die
  geplante Geschwindigkeit (4.9), im Zustand STOP 0.
- Die Befehle der Spurfolge auf `/cmd_vel_lane` liefern Lenkung und Wunschgeschwindigkeit.
  Die Spurfolge sendet auch während des Stopps weiter. Befehle älter als 0,5 s gelten nicht
  mehr.
- `/person_stop/stop` (Bool) meldet den Zustand.
- Beim Beenden des Nodes wird einmal 0 gesendet.

### 4.9 Geschwindigkeitsplanung (`st_planner.py`)

**Warum:** STOP/DRIVE kann nicht *vor* einer noch weit entfernten Person durchfahren und
fährt nach einem Stopp sofort mit voller Geschwindigkeit los. Der Planer behält den Weg der
Spurfolge bei und wählt nur die Geschwindigkeit (Trennung von Weg und Geschwindigkeit).

1. **Weg:** `spur_folgen` veröffentlicht den Weg, dem sie folgt, auf `/lane/path`
   (`nav_msgs/Path`, `odom`, 3,5 m). `person_stop` schneidet ihn auf 3 m in Schritten von
   0,05 m zu. Ist er älter als 0,5 s, wird der Bogen des aktuellen Befehls benutzt.
2. **ST-Diagramm:** Raster aus Wegposition (0–3 m) × Zeit (0–4 s, Schritt 0,1 s). Jeder
   Track wird wie in 4.6 vorhergesagt (außer Sicht auch mit Umkehr-Hypothese, neue Tracks
   auch mit Annäherungs-Hypothese). Eine Zelle
   ist belegt, wenn die Person dem Wegpunkt näher kommt als `half_width` + Unsicherheit
   (1 σ, höchstens 0,3 m). Jede belegte Zelle wird zeitlich um ±0,5 s verbreitert
   (Verzögerung Bild → Befehl, Fehler der Vorhersage).
3. **Kandidaten:** 12 konstante Zielgeschwindigkeiten zwischen 0 und der Geschwindigkeit
   der Spurfolge sowie „5 cm vor der ersten belegten Zelle anhalten“, alle mit der
   Beschleunigungsgrenze 0,5 m/s². Geprüft wird die ganze Länge des Roboters. Gewählt wird
   der gültige Kandidat, der in 4 s am weitesten kommt. So fährt der Roboter vor einer
   Person durch, wenn die Zeit reicht, fährt langsamer, um hinter ihr anzukommen, oder hält
   vor ihrem Laufweg.
4. **Vorlassen merken:** Hat der Roboter entschieden, eine Person vorzulassen, gilt das,
   bis sie den Weg verlassen hat. Eine leicht geänderte Vorhersage lässt ihn nicht doch
   noch vor ihr losfahren.
5. **Befehl:** Die Lenkung der Spurfolge wird mit dem Verhältnis der Geschwindigkeiten
   skaliert, der Roboter bleibt so auf derselben Kurve. Dreht die Spurfolge auf der Stelle
   (unter 0,02 m/s), wird der Befehl durchgereicht.
6. **Sicherheitsnetz:** Der Not-Stopp-Korridor (4.6, 0,6 m, 0,8 s) mit der Stop-Logik aus
   4.7 hält den Roboter sofort an. Ebenso hat das Halten des Sonderfalls
   Treppe (5.) Vorrang.

Das ST-Diagramm wird auf `/person_stop/st_graph` angezeigt (6.).

### 4.10 Gelernte Querungen (`map_of_dynamics.py`, „Map of Dynamics“)

**Warum:** Die Kamera sieht nur 60°. Eine Person, die von der Seite kommt, wird oft zu spät
gesehen. Der Roboter lernt deshalb während der Fahrt, **wo, in welche Richtung, wie schnell
und in welchem Takt** Personen laufen. Das ist kein neuronales Netz, sondern eine Zählung,
ähnlich STeF-map/CLiFF-map aus der Forschung.

- **Lernen:** Jeder bestätigte Track, der im aktuellen Bild erkannt wurde, zählt einen
  Durchgang in der 0,25-m-Zelle, in die er wechselt (ab 0,2 m/s; dieselbe Zelle
  frühestens nach 1 s wieder). Gespeichert werden die Richtung (8 Klassen zu 45°), die
  Geschwindigkeit und die Zeit. Alle Zählungen halbieren sich alle 10 min.
- **Takt:** Je Zelle die letzten zwei Abstände zwischen Durchgängen. Vorhergesagt wird der
  vorletzte. Der Querläufer wechselt zwischen etwa 8 s und 4 s, ein Mittelwert läge jedes
  Mal 2 s daneben. Lücken über 30 s sind kein Takt.
- **Querung erkennen:** Ein Wegpunkt ist eine gelernte Querung, wenn Zellen im Umkreis von
  0,3 m mindestens 2-mal **quer** zum Weg (über 45°) passiert wurden. Wer längs der Spur
  läuft, erzeugt keine.
- **Haltepunkt:** Gesperrt wird ab dem nächstgelegenen Teil der Laufline: der ersten Zelle,
  die für sich mindestens 2-mal quer passiert wurde, oder einem gelernten Pausenort in der
  Querung (z. B. die Ecke, an der der Quadrat-Läufer auf die Spur tritt und abbiegt). Die
  Front des Roboters hält 0,3 m (`hold_clearance`) Abstand zum Körperrand einer Person dort
  (Radius 0,25 m, `person_radius`), also 0,55 m vor der Zellmitte. Vorher galt ±0,45 m um
  die Mitte der Querung; lag hinter der Ecke eine Kurve des Wegs, wurden Ecke und Kurve zu
  einer Querung zusammengefasst, gemeldet in der Kurve, und der Roboter hielt auf der Ecke,
  genau auf der Linie des Läufers.
- **Haltepunkt bleibt stehen** (`CrossingMemory`): Ist der Haltepunkt einer Querung
  höchstens `slow_distance` (1 m) voraus, werden der nächste Punkt der Laufline und der
  Querungspunkt im `odom`-System festgehalten. Spätere Meldungen derselben Querung
  (innerhalb 0,5 m) behalten Takt und Rückkehrzeiten der Karte, aber diese Lage. Ohne
  das wanderte der Querungspunkt mit den 0,25-m-Zellen um 0,1–0,2 m pro Zyklus. Der
  wartende Roboter rückte dadurch bei jedem Durchgang ~8 cm näher (mitgeschnitten:
  9,23 → 9,31 → 9,39 m, am Ende 12 cm statt 0,3 m zum Körperrand). Nach 2 s ohne Meldung
  wird die Querung vergessen.
- **Losfahren mit Reserve, dann nicht mehr umentscheiden:** Über eine gelernte Querung
  fährt der Roboter nur, wenn er `free_margin` (0,5 s) plus Zeitpuffer (0,5 s) vor der
  erwarteten Rückkehr drüben ist. Ist er losgefahren, gilt die Querung als `committed` und
  wird nicht mehr gesperrt. Er bleibt also nicht auf halbem Weg auf der Linie des Läufers
  stehen. Die Entscheidung fällt weg, wenn der Roboter 0,5 s steht (`COMMIT_HOLD`), z. B.
  weil der Not-Stopp eine gesehene Person meldet. Danach wird neu entschieden. Personen,
  die die Kamera sieht, decken Tracker und Not-Stopp weiter ab. Warum 0,5 s und nicht
  mehr: Der Querläufer lässt nach dem Gang zum 5,4-s-Ende ~8 s Lücke, der Roboter braucht
  vom Haltepunkt 5,2 s plus 0,5 s Puffer. Es bleiben ~0,9 s, und er verlässt den
  Haltepunkt erst ~1 s nach dem Durchgang. Mit 1 s Reserve verpasste er jede Lücke und
  wartete jeweils einen ganzen Zyklus (12 s).
- **Langsam heran:** höchstens 0,12 m/s, solange die Laufline 1,5–0,8 m voraus ist. Die
  Kamera hat so mehr Zeit, einen Läufer zu sehen.
- **Phantom-Person:** Lief dort kürzlich jemand (innerhalb von 2,5 Abständen, höchstens
  40 s) und sieht die Kamera die Laufline nicht auf beiden Seiten weit genug, wird die
  Querung im ST-Diagramm ab dem erwarteten nächsten Durchgang gesperrt (letzter Durchgang
  + 0,7 × Abstand). Der Roboter quert dann nur in einer Lücke und mit voller
  Geschwindigkeit.
- **Sperre hinter dem Horizont:** Aus dem Stand vor der Linie braucht der Roboter etwa 6 s
  über die Querung, länger als der Horizont von 4 s. Liegt der erwartete Durchgang hinter
  dem Horizont, aber bevor der Roboter bei voller Fahrt drüben wäre, wird die Querung
  trotzdem gesperrt (im letzten Zeitschritt). Sonst würde er hineinfahren und auf der
  Linie des Läufers bremsen müssen.
- **Wie lange Personen weg sind (Verweildauer):** Zwei Dinge werden gelernt.
  - **Rückkehrzeit je Richtung:** Wird eine Zelle in Gegenrichtung erneut passiert, wird
    die Zeit seit dem vorigen Durchgang für dessen Richtung gespeichert (Hinweg + Pause +
    Rückweg, die letzten 8). Dafür muss nur die Querung selbst im Bild sein. Das ist
    wichtig, weil die Spur die Linie des Querläufers fast rechtwinklig kreuzt und die
    Kamera dabei die Enden der Linie nicht sieht.
  - **Pausen:** Ein Track, der gehend gesehen wurde, dann steht (unter 0,4 m/s) und
    später weitergeht (0,5 m entfernt), trägt die Dauer seiner Pause an dieser Stelle ein
    und ob er danach umgekehrt ist. Gezählt werden nur Pausen von 1 bis 30 s, deren Anfang
    und Ende gesehen wurden und in denen die Person mindestens die Hälfte der Zeit
    wirklich stand. Wendungen an Ecken bremsen den Track nur kurz ab und zählen nicht.
    Pro Stelle werden die letzten 8 Pausen gespeichert, vorhergesagt wird 0,9 × die
    kürzeste.

  Der Querläufer pausiert an einem Ende seiner Linie 5,4 s, am anderen 1,4 s (jeweils mit
  Umdrehen).
- **Rückkehr statt Takt:** Die Rückkehr der Person zur Querung wird in dieser Reihenfolge
  vorhergesagt:
  1. **Person gesehen, wie sie an einem Pausenort steht:** gesperrt ab Ende der gelernten
     Pause plus Rückweg. Das gilt auch, wenn die Kamera die Linie sieht, denn der Tracker
     kann nicht wissen, wann jemand losgeht. Wurde die Ankunft nicht gesehen, ist unbekannt,
     seit wann sie steht: Sie kann jederzeit losgehen.
  2. **Gelernte Rückkehrzeit** für die Richtung des letzten Durchgangs: die kürzeste der
     letzten 8, aus der Kartenzelle am Weg des Roboters (weiter die Linie entlang kehrt die
     Person früher zurück). Ohne Abschlag, der Zeitpuffer des Planers (0,5 s) ist die
     Reserve; der Faktor 0,9 gilt nur für Pausendauern.
  3. **Pausenort voraus**, an dem Personen umkehren: Hinweg, Pause, Rückweg.

  Nach einem Durchgang zum 5,4-s-Ende hat der Roboter so etwa 7 s zum Queren, nach einem
  Durchgang zum anderen Ende wartet er. Kommt die Person nicht wie gelernt zurück
  (später als die längste gesehene Rückkehr + 2 s), wird die Vorhersage verworfen und der
  Takt gilt wieder. Im Statusbild steht dann z. B. `learned return, back in 5.2 s`. In
  RViz sind die Pausenorte als hellblaue Scheiben mit ihrer Dauer zu sehen
  (`turns back` = Personen kehren dort um).
- **Freigabe nach dem Vorbeigehen:** Die Karte merkt sich, welcher Track zuletzt durch die
  Querung ging und wo er zuletzt gemessen wurde. Dreht die Person sofort um, ist sie
  frühestens nach (Abstand − 0,45 m) / Gehgeschwindigkeit zurück. Liegt das später als
  Takt oder Rückkehrzeit, gilt diese Schranke. Solange die Kamera die Person weggehen
  sieht, wächst das freie Fenster. Außer Sicht zählt es ab der letzten Messung herunter.
  Das hilft vor allem bei einer Person, die nur in eine Richtung vorbeigeht und deren Takt
  noch nicht gelernt ist: Ohne Schranke würde der Standardtakt (0,7 × 4 s) die Querung
  schon 2,8 s nach dem Durchgang wieder sperren. Die Schranke gilt nur für diese eine
  Person. Andere Personen, die die Kamera sieht, deckt der Tracker ab. Im Statusbild steht
  dann z. B. `track 5 left, 3.2 m away, back in 2.8 s`.
- **Diagnose im Log:** Ändert sich bei einer gelernten Querung voraus der Zustand oder die
  Quelle der Vorhersage, schreibt der Knoten eine Zeile, z. B.
  `learned crossings: s=1.20 m: blocked from 1.4 s (default rhythm 4.0 s, in 1.4 s)`.
  Zustände: `blocked`, `free` (Roboter ist vor dem nächsten Durchgang drüben),
  `in view` (Kamera sieht die Zugänge), `idle` (niemand ist kürzlich gequert), `on it`
  (Roboter steht schon auf der Querung), `committed` (Roboter fährt hinüber, siehe
  oben). Findet der Planer kein freies Profil, nennt er,
  was selbst den Stillstand trifft, z. B.
  `no free profile, braking: track 3 (approaching) at 0.4 s`.
- **Startgeschwindigkeit:** Neue Tracks starten mit der typischen Geschwindigkeit ihrer
  Zelle statt mit 0 (ab 2 Durchgängen, mindestens 60 % in eine Richtung).
- **Jede Fahrt beginnt mit einer leeren Karte** und lernt von vorn. Das ist der
  allgemeinste Fall: Über die Personen ist vorher nichts bekannt. Gespeichert wird jede
  Minute und beim Beenden in `~/.ros/dl_autonomous_driving/map_of_dynamics.json`, zum
  Ansehen. Mit `mod.load_on_start: true` macht die nächste Fahrt damit weiter. Geladene
  Durchgänge zählen dann nicht als „kürzlich“, und die Karte passt nur bei gleichem
  Startpunkt (`odom`-System).

---

## 5. Sonderfall Treppe

### 5.1 Problem

An der Treppe läuft eine Person immer wieder quer über die Spur hin und her. Die normale
Korridorprüfung lässt den Roboter nach jedem Durchgang weiterfahren. Er kommt so mit jedem
Durchgang näher an die Linie der Person heran, bis die zurückkehrende Person in ihn
hineinläuft.

### 5.2 Lösung

Der Roboter wartet **vor der Linie der Person** und fährt hinüber, sobald die Kamera die
Person **an der Treppe** zeigt. Die Zeiten der Person werden dabei nicht benutzt.

Zwei Teile:

1. **Node `person_at_stairs`:** Ist die Person an der Treppe? (5.3)
2. **`stairs_crossing.py` in `person_stop`:** Wo und wie lange wird gewartet? (5.4)

### 5.3 Ist die Person an der Treppe? (`person_at_stairs.py`, `person_at_stairs_node.py`)

**Treppe finden:** Ein auf die Treppe der Halle nachtrainiertes YOLO11s
(`yolo11s_stiegen.pt`, eine Klasse „stair“, Konfidenz ≥ 0,5) läuft auf jedem Kamerabild.
Die Entfernung der Treppe kommt aus der Unterkante der Box, projiziert auf den Boden wie bei
Personen. `stairs_visible` wird gemeldet, wenn die Treppe in 3 Bildern in Folge erkannt
wurde **und** höchstens 4 m entfernt ist. Treppen weit im Hintergrund starten den Sonderfall
nicht.

**Treppenseite:** Die Seite des Bildes (links/rechts), auf der die Treppe liegt, wird
gespeichert. Sie ändert sich erst, wenn die Treppe 3 Bilder in Folge auf der anderen Seite
liegt. Dann kommt der Roboter aus der anderen Richtung, und der Zustand wird zurückgesetzt.

**Zone jeder Person:** Der Node benutzt die Personenboxen von `person_detector` und die
Linienmaske von `yellow_line_unet`, statt beide Netze ein zweites Mal laufen zu lassen. Er
zieht im Bild eine Linie vom Roboter (unten Mitte) zum Fußpunkt der Person:

| Linie kreuzt eine gelbe Linie? | Fußpunkt | Zone |
|---|---|---|
| nein | | **Spur** |
| ja | auf der Treppenseite des Bildes oder nahe der Treppenbox (0,65 Personenhöhen) | **Treppenseite** |
| ja | auf der anderen Seite | **andere Seite** |
| ja | Treppenseite noch unbekannt | unbekannt |

Die Maske wird dafür um 5×5 px verbreitert. Die letzten 6 px vor dem Fuß zählen nicht, damit
eine Person, die direkt auf einer Linie steht, nicht als „dahinter“ gilt.

**Richtung:** Personen werden über ihren Fußpunkt von Bild zu Bild verfolgt (größter Sprung
25 % der Bildbreite). Die seitliche Bewegung über die letzten 6 Bilder (mindestens 3 % der
Breite) ergibt „zur Treppe“ oder „weg“.

**Zustand `at_stairs`:** bleibt erhalten, auch wenn die Person verdeckt oder aus dem Bild ist.

| wird wahr | wird falsch |
|---|---|
| 3 Bilder in Folge eine Person auf der Treppenseite | 3 Bilder in Folge niemand auf der Treppenseite, aber jemand auf der anderen Seite oder in der Spur mit Richtung „weg“ |
| eine Person mit Richtung „zur Treppe“ verlässt das Bild am Rand der Treppenseite | eine Person mit Richtung „weg“ verlässt das Bild am anderen Rand |

Bilder ohne Personen unterbrechen die Zählung nicht.

Die Logik ist unverändert aus `tools/person_bei_stiege.py` übernommen. Auf 4834
aufgenommenen Bildern liefern beide dieselben Ergebnisse.

Maske und Treppenbox werden nur mit einer Detektion kombiniert, wenn ihre Bilder höchstens
1 s (`max_age`) auseinander liegen.

### 5.4 Wo und wann gewartet wird (`stairs_crossing.py`)

Zustandsautomat in `person_stop`:

```
  off ──Treppe sichtbar──► approach ──Front 0,5 m vor dem Querungspunkt──► wait
   ▲                          │                                            │ Person kommt an der
   │  Querungspunkt passiert  │ Punkt nicht mehr auf dem Weg               │ Treppe an, während
   │  (0,4 m), > 10 s, ...    ▼                                            ▼ der Roboter wartet
   └──────────────────────── off ◄──────────────────────────────────────  pass
                                         Person verlässt die Treppe, bevor  │
                                         die Front über der Linie ist ──► wait
```

- **approach:** Jedes Mal, wenn ein bestätigter, sichtbarer Track die **Achse des
  Roboters** (= Spurmitte) zwischen der Roboterfront und 3 m voraus kreuzt, wird der
  Kreuzungspunkt im Odometrie-System gespeichert. Ein späterer Durchgang ist aus der Nähe
  gesehen und deshalb genauer, er ersetzt den alten. Liegt der Punkt mehr als 0,5 m neben
  der Achse, hat die Spur abgebogen, und der Sonderfall endet.
- **wait:** Halten, bis die Person an der Treppe **ankommt, während der Roboter wartet**.
  Ist sie schon an der Treppe, wenn der Roboter ankommt, wartet er, bis sie zurückgekommen
  und wieder zur Treppe gegangen ist. Sonst könnte sie gerade im Begriff sein, die Treppe
  zu verlassen.
- **pass:** hinüberfahren. Für Personen außer Sicht gilt hier **keine** Umkehr-Hypothese,
  denn die Person ist bekanntlich an der Treppe. Verlässt sie die Treppe, bevor die
  Roboterfront über der Linie ist, wird wieder gewartet. Zurück zu *off*, wenn `base_link`
  0,4 m hinter der Linie ist (Roboterheck 0,10 + Personenradius 0,25 + Reserve).
- **Rückfallebene:** nach 30 s Warten (`max_wait`) oder 10 s in *pass* (`max_pass_time`)
  gilt wieder das normale Verhalten.

Der Not-Stopp-Korridor bleibt in allen Zuständen aktiv. Der Sonderfall fügt nur ein
zusätzliches Halten hinzu, ohne Hysterese, weil das Zeitfenster, bis die Person die Treppe
wieder verlässt, kurz ist.

Ohne den Node `person_at_stairs` (`stairs:=false`) wird der Sonderfall nie aktiv.

**Zusammenspiel mit dem Planer:** Das Halten in *wait* hat Vorrang vor dem Planer (4.9), es
wird 0 gesendet. In *pass* entscheiden Planer und gelernte Querungen (4.10) weiter über die
Geschwindigkeit. Die Umkehr-Hypothese entfällt dann auch im ST-Diagramm. Beide Teile
behandeln denselben Querläufer: die Treppe über das Bild („Person ist an der Treppe“), die
gelernte Querung über den Takt.

---

## 6. Statusbild

`/person_stop/status_image`, im Gesamtsystem in `rqt_image_view` angezeigt:

- **oben links:** Anzahl Personen, Rechenzeit, Boxen mit Entfernung (vom Detector)
- **oben rechts:** rotes **STOP** oder grünes **DRIVE** mit Grund, bei aktivem Sonderfall
  zusätzlich `stairs: <zustand>`
- **unten rechts:** Vogelperspektive (60 px/m)
  - weißes Quadrat: Roboter, cyan Linien: Sichtfeld
  - blaues Band: Not-Stopp-Korridor
  - Punkte: Personen (gefüllt = erkannt, Ring = außer Sicht) mit vorhergesagtem Weg über
    0,8 s, **rot** bei Konflikt
  - magenta Querlinie: Querungspunkt an der Treppe
- Im Grund steht die geplante Geschwindigkeit und das gewählte Profil, z. B.
  `0.12 m/s: stop at 0.85 m | yield to 3` (`yield to` = diese Tracks werden vorgelassen,
  `learned crossing ahead` = langsam vor einer gelernten Querung).

`/person_stop/st_graph` (5 Hz) zeigt das ST-Diagramm: x = Zeit (0–4 s),
y = Weg (0–3 m). Rot: von einer vorhergesagten Person belegt; dunkelrot: Zeitpuffer;
magenta: gelernte Querung (Phantom-Person); grau: geprüfte Profile; grün: gewähltes Profil.

In RViz (Fixed Frame `odom`) zeigen `/person_stop/map_of_dynamics` (Map, je heller, desto
mehr Durchgänge) und `/person_stop/map_of_dynamics_arrows` (MarkerArray, Hauptrichtung je
Zelle) die gelernte Karte, `/lane/path` (Path) den geplanten Weg.

`/person_at_stairs/debug_image` (eigenes Fenster, `show_stairs_debug`) zeigt Linien (gelb), Treppenbox mit Entfernung (blau), jede
Person in der Farbe ihrer Zone mit der entscheidenden Linie zum Fußpunkt (grün = Spur, rot =
Treppenseite, orange = andere Seite, grau = unbekannt) und oben den Zustand.

---

## 7. Starten

```bash
source setup_env.sh

# Gesamtsystem: Simulation, Personenerkennung, Linienerkennung, Spurfolge, person_stop,
# person_at_stairs und Statusfenster
ros2 launch dl_autonomous_driving autonomous_driving.launch.py
ros2 launch dl_autonomous_driving autonomous_driving.launch.py seed:=42 rviz:=false
ros2 launch dl_autonomous_driving autonomous_driving.launch.py --show-args

# Nur Simulation + Personenerkennung mit eigenem Debug-Fenster
ros2 launch dl_autonomous_driving person_detection.launch.py
ros2 launch dl_autonomous_driving person_detection.launch.py show_debug:=false
```

**`autonomous_driving.launch.py`** bindet ein:

- `person_detection.launch.py` (Simulation + `person_detector`, ohne eigenes Debug-Fenster)
- `yellow_line_unet/spur_folgen.launch.py` (`detect` + `spur_folgen`). In dieser Gruppe wird
  `/cmd_vel` auf `/cmd_vel_lane` umgeleitet (`SetRemap`).
- `person_stop` mit `config/person_stop.yaml`
- `person_at_stairs` mit `config/person_at_stairs.yaml` (abschaltbar mit `stairs:=false`)
- drei `rqt_image_view`-Fenster:
  - Statusbild `/person_stop/status_image` (abschaltbar mit `show_status:=false`)
  - Treppen-Debugbild `/person_at_stairs/debug_image` (abschaltbar mit
    `show_stairs_debug:=false`, öffnet sich nur bei `stairs:=true`)
  - Draufsicht der Spurfolge `/lane/birdseye` mit Skelett, Weg und Kreuzung (abschaltbar
    mit `show_lane_debug:=false`)

Alle Argumente der eingebundenen Launch-Dateien lassen sich hier setzen (z. B.
`v_max:=0.15`, `drive:=false`, `start_sim:=false`).

| Argument | Standard | Bedeutung |
|---|---|---|
| `stop_params_file` | `config/person_stop.yaml` | Parameter von `person_stop` |
| `show_status` | true | Statusfenster öffnen |
| `show_stairs_debug` | true | Fenster mit dem Treppen-Debugbild öffnen |
| `show_lane_debug` | true | Fenster mit der Draufsicht der Spurfolge öffnen |
| `stairs` | true | Sonderfall Treppe |
| `stairs_params_file` | `config/person_at_stairs.yaml` | Parameter von `person_at_stairs` |
| `start_sim` | true | Simulation mitstarten |
| `show_debug` | true (im Gesamtsystem false) | Debug-Fenster des Detectors |
| `params_file` | `config/person_detector.yaml` | Parameter von `person_detector` |

Alle Nodes dieses Pakets laufen mit `use_sim_time: true`.

## 8. Parameter

Jeder Wert ist in der YAML-Datei **begründet** (Gehgeschwindigkeiten, Bremsweg,
Verzögerung, Kamerageometrie). Hier die Übersicht.

**`config/person_detector.yaml`**

| Parameter | Wert | Bedeutung |
|---|---|---|
| `model` | `yolo11s.pt` | COCO-Modell, Kompromiss aus Genauigkeit und Geschwindigkeit |
| `confidence_threshold` | 0.4 | unterdrückt Fehlalarme an Regalen, behält nur teilweise sichtbare Personen |
| `iou_threshold` | 0.5 | doppelte Boxen derselben Person zusammenfassen |
| `image_size` | 640 | = Kamerabreite, keine Verkleinerung |
| `device` | `""` | automatisch (GPU, falls vorhanden) |
| `camera_height` | 0.21 m | 0,20 m über `base_link` + 0,01 m |
| `camera_pitch` | −0.0124 rad | Burger steht 0,71° nach hinten geneigt |

**`config/person_stop.yaml`**

| Gruppe | Parameter | Wert |
|---|---|---|
| | `release_delay` | 0.5 s |
| | `detection_timeout` | 3.0 s |
| | `odom_topic` | `/odom` |
| | `path_topic`, `path_timeout` | `/lane/path`, 0.5 s |
| `corridor` | `length`, `half_width` | 0.6 m, 0.45 m |
| | `horizon`, `time_step` | 0.8 s, 0.1 s |
| | `sigma_factor`, `max_margin` | 1.0, 0.3 m |
| `st` | `length`, `path_step` | 3.0 m, 0.05 m |
| | `horizon`, `time_step` | 4.0 s, 0.1 s |
| | `v_max`, `accel`, `speed_levels` | 0.22 m/s, 0.5 m/s², 12 |
| | `time_buffer` | 0.5 s |
| | `half_width`, `sigma_factor`, `max_margin` | 0.45 m, 1.0, 0.3 m |
| | `robot_front`, `robot_rear`, `stop_gap` | 0.038 m, 0.102 m, 0.05 m |
| `mod` | `enabled`, `file`, `save_period`, `load_on_start` | true, `~/.ros/dl_autonomous_driving/map_of_dynamics.json`, 60 s, false |
| | `cell_size`, `half_life` | 0.25 m, 600 s |
| | `min_speed`, `max_interval` | 0.2 m/s, 30 s |
| | `hotspot_passes`, `hotspot_radius`, `crossing_angle` | 2, 0.3 m, 45° |
| | `default_interval`, `interval_factor` | 4.0 s, 0.7 |
| | `recent_factor`, `max_recent` | 2.5, 40 s |
| | `slow_distance`, `slow_speed` | 1.0 m, 0.12 m/s |
| | `person_radius`, `hold_clearance` | 0.25 m, 0.3 m |
| | `free_margin` | 0.5 s |
| | `prior_passes`, `prior_share`, `prior_sigma` | 2, 0.6, 0.6 m/s |
| | `pause_speed`, `pause_radius` | 0.4 m/s, 0.5 m |
| | `pause_min`, `max_pause` | 1.0 s, 30 s |
| | `pause_factor`, `pause_memory`, `pause_min_count` | 0.9, 8, 0.5 |
| | `standing_timeout` | 10 s |
| `tracker` | `process_noise` | 1.0 m²/s³ |
| | `initial_speed_sigma` | 1.5 m/s |
| | `gate` | 9.21 (Chi² 99 %, 2 FG) |
| | `confirm_hits`, `max_misses` | 3, 3 |
| | `coast_time` | 3.0 s |
| | `approach_speed`, `unknown_hits`, `unknown_speed_sigma`, `unknown_time` | 1.35 m/s, 4, 0.7 m/s, 0.5 s |
| `stairs` | `wait_distance` | 0.5 m |
| | `robot_front` | 0.038 m |
| | `crossing_range` | 3.0 m |
| | `lane_tolerance` | 0.5 m |
| | `stairs_timeout` | 10 s |
| | `pass_distance` | 0.4 m |
| | `max_wait`, `max_pass_time` | 30 s, 10 s |
| `camera` | `camera_x` | 0.08 m |
| | `near_limit`, `max_range` | 0.3 m, 8.0 m |
| | `edge_factor` | 0.9 |
| | `sigma_min`, `sigma_forward_growth`, `sigma_lateral_growth` | 0.05, 0.03, 0.02 |

**`config/person_at_stairs.yaml`**

| Parameter | Wert | Bedeutung |
|---|---|---|
| `model` | `yolo11s_stiegen.pt` | Treppen-Modell |
| `confidence_threshold` | 0.5 | |
| `max_age` | 1.0 s | Maske/Treppenbox und Detektion höchstens so weit auseinander |
| `max_distance` | 4.0 m | Treppe zählt erst ab dieser Nähe als „voraus“ |
| `camera_height`, `camera_pitch` | 0.21 m, −0.0124 rad | wie im Detector |
| `margin` | 0.65 | Personenhöhen neben der Treppenbox gelten als „an der Treppe“ |
| `confirm` | 3 | Bilder in Folge für eine Änderung |
| `track_dist` | 0.25 | größter Sprung des Fußpunkts (Anteil der Bildbreite) |
| `track_memory` | 2.0 s | Person vergessen nach |
| `min_shift` | 0.03 | seitliche Bewegung für eine Richtung |
| `edge` | 0.05 | so nah am Bildrand gilt als „verlässt das Bild“ |

## 9. Topics

| Topic | Typ | Von → An |
|---|---|---|
| `/camera/image_raw` | `sensor_msgs/Image` | Gazebo → person_detector, person_at_stairs |
| `/camera/camera_info` | `sensor_msgs/CameraInfo` | Gazebo → person_detector, person_stop, person_at_stairs |
| `/person_detector/detections` | `vision_msgs/Detection2DArray` | person_detector → person_stop, person_at_stairs |
| `/person_detector/debug_image` | `sensor_msgs/Image` | person_detector → person_stop (Statusbild) |
| `/yellow_lines/mask` | `sensor_msgs/Image` (mono8) | detect → person_at_stairs |
| `/odom` | `nav_msgs/Odometry` | Gazebo → person_stop |
| `/cmd_vel_lane` | `geometry_msgs/TwistStamped` | spur_folgen → person_stop |
| `/lane/path` | `nav_msgs/Path` (`odom`) | spur_folgen → person_stop |
| `/cmd_vel` | `geometry_msgs/TwistStamped` | person_stop → Roboter |
| `/person_stop/stop` | `std_msgs/Bool` | person_stop (true = steht) |
| `/person_stop/status_image` | `sensor_msgs/Image` | person_stop → rqt_image_view |
| `/person_stop/st_graph` | `sensor_msgs/Image` | person_stop |
| `/person_stop/map_of_dynamics` | `nav_msgs/OccupancyGrid` | person_stop → RViz |
| `/person_stop/map_of_dynamics_arrows` | `visualization_msgs/MarkerArray` | person_stop → RViz |
| `/person_at_stairs/at_stairs` | `std_msgs/Bool` | person_at_stairs → person_stop |
| `/person_at_stairs/stairs_visible` | `std_msgs/Bool` | person_at_stairs → person_stop |
| `/person_at_stairs/debug_image` | `sensor_msgs/Image` | person_at_stairs |

## 10. Modelle

| Datei | Verwendet von | Herkunft |
|---|---|---|
| `yolo11s.pt` | `person_detector` | COCO-vortrainiert, von `install.sh` heruntergeladen |
| `yolo11s_stiegen.pt` | `person_at_stairs` | auf die Treppe nachtrainiert mit `tools/stiegen_dataset.py` |
| `yoloe-11s-seg.pt`, `yoloe-11s-seg-pf.pt` | nur `tools/` | YOLOE zum Vorbeschriften der Treppen-Bilder |
| `yolo11s_stiegen_v1/v2.pt`, `yolo11s_untere_stufen*.pt`, `yolo11s_pfosten.pt` | nicht verwendet | Zwischenstände und Varianten (ganze Treppe, untere Stufen, Geländerpfosten) |

**Treppen-Datensatz** (`tools/stiegen_dataset.py`): Bilder aus einer Bildschirmaufnahme der
Gazebo-GUI oder aus einem ROS-Bag der Roboterkamera, vorbeschriftet mit YOLOE (kennt
„stair“, „stairs“, „stairwell“), von Hand durchgesehen, schlechte Bilder entfernt, dann in
Training und Validierung aufgeteilt.

Alle `.pt`-Dateien in `models/` werden beim `colcon build` nach `share/` installiert.
Ein reiner Dateiname im Parameter `model` wird dort gesucht.

## 11. Tests

```bash
cd dl_autonomous_driving && python3 -m pytest test
```

| Datei | Prüft |
|---|---|
| `test_ground_projection.py` | Lochkamera-Geometrie, seitlicher Versatz, Horizont, Neigung hin und zurück, ungültige Parameter |
| `test_person_stop.py` | Pose-Umrechnung, Odometrie-Interpolation, Tracker (Geschwindigkeit, zwei Personen, Fehldetektion, Löschen, Weiter-Vorhersagen), Kameramodell, Korridor (Kurve, Konflikt, weggehende/stehende Person, Person außer Sicht, Umkehr, weggehende Person außer Sicht mit gelernter Geschwindigkeit), Stop-Logik (Start, frei, Hysterese, Ausfallsicherung) |
| `test_stairs.py` | Treppenseite, Zonen, Zustand an/aus, Seitenwechsel, Querungspunkt, Warten/Passieren, Person schon an der Treppe, erneutes Warten, Aufgeben nach `max_wait`, Umkehr-Hypothese abschaltbar |
| `test_st_planner.py` | Weg zuschneiden, Personen hinter dem Roboter, Zeitpuffer; Planer: frei beschleunigen, vor stehender Person halten, späte ferne Querung, nahe Querung abwarten, vorher durchfahren, Vorlassen merken und aufheben, Gegenverkehr bremsen; Karte: Querung und Takt lernen, Längsverkehr ist keine Querung, Vergessen, erwarteter Durchgang, Startgeschwindigkeit, Speichern/Laden, wechselnder Takt, Prüfpunkte der Laufline, Haltepunkt 0,3 m vor der nächsten Laufline, Querung nah voraus bleibt am Platz, ferne folgt der Karte, Vergessen nach 2 s, zwei Querungen getrennt gehalten; Planer: Fahrzeit mit Beschleunigung, Querung mit Sperre hinter dem Horizont wird nicht befahren; Pausen und Rückkehr: Ort und Dauer lernen, Pausen ohne gesehene Ankunft und bloßes Abbremsen zählen nicht, Rückkehrzeit je Richtung nur aus Durchgängen, Rückkehrzeit aus der Zelle am Weg, Pausenort voraus, gesehene stehende Person, verspätete Rückkehr fällt auf den Takt zurück, Speichern/Laden |
| `test_flake8.py`, `test_pep257.py` | Codestil |

## 12. Grenzen

- **Nur Simulation.** Die Zahlen (Gehgeschwindigkeiten, Kameraneigung) stammen aus Gazebo.
- **Ebener Boden angenommen.** Die Entfernung über die Bodenebene stimmt nur, wenn die Füße
  auf derselben Ebene stehen wie der Roboter.
- **Personen am Bildrand** werden vom vortrainierten Modell spät erkannt, wenn sie nur
  teilweise sichtbar sind.
- **Konstante Geschwindigkeit** im Tracker. Umkehrungen außer Sicht werden nur über die
  zusätzliche Hypothese abgedeckt.
- **Gelernte Karte** liegt im `odom`-System und passt nur bei gleichem Startpunkt. Der Takt
  kennt nur zwei abwechselnde Pausen.
- **Pausen-Lernen:** Eine kurze Eckwende (0,5 s) wird manchmal als Pause von 1,0–1,4 s
  gelernt. Weil die Person dort nicht umkehrt, ergibt das keine Rückkehr-Vorhersage.
  Personen, die von der Seite außerhalb des 60°-Bildwinkels kommen, sieht die Kamera nicht
  (Prüflauf Seed 3: 0,34 m beim Überqueren des Wegs des Quadrat-Läufers).
- **Sonderfall Treppe** ist auf genau eine Treppe mit einer querenden Person zugeschnitten.
