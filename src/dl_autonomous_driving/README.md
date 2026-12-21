# dl_autonomous_driving – Personen erkennen, Kreuzungen lernen, sicher queren

Dieses Paket verbindet die Spurfolge aus `yellow_line_unet` mit einer kamerabasierten
Personenerkennung. Der Roboter folgt der Spur. Sieht er eine Person, die seinen Weg kreuzt,
fährt er vor die Kreuzung, hält an und **beobachtet**, wie sich die Person verhält. Was er
dabei lernt, trägt er in die **Map of Dynamics** ein. Er fährt erst rüber, wenn die Person
nach dem Gelernten nicht zurück sein kann, bevor er durch ist.

Diese README beschreibt die komplette Logik. Installation und Gesamtüberblick stehen in der
[Haupt-README](../../README.md).

## Inhalt

1. [Überblick](#1-überblick)
2. [Dateien](#2-dateien)
3. [person_detector: Personen finden und Entfernung schätzen](#3-person_detector-personen-finden-und-entfernung-schätzen)
4. [person_stop: Kreuzungen beobachten und queren](#4-person_stop-kreuzungen-beobachten-und-queren)
5. [Statusbild und RViz](#5-statusbild-und-rviz)
6. [Starten](#6-starten)
7. [Parameter](#7-parameter)
8. [Topics](#8-topics)
9. [Modelle](#9-modelle)
10. [Ergebnisse der Szenario-Simulation](#10-ergebnisse-der-szenario-simulation)
11. [Grenzen und offene Punkte](#11-grenzen-und-offene-punkte)

---

## 1. Überblick

```
                      /camera/image_raw, /camera/camera_info
        ┌──────────────────────┴───────────────────────┐
        ▼                                              ▼
 yellow_line_unet/detect                     person_detector (YOLO11s)
        │ /yellow_lines/mask                           │ /person_detector/detections
        ▼                                              │ (Bodenposition je Person)
 yellow_line_unet/spur_folgen                          ▼
        │ /cmd_vel_lane, /lane/path ─────────► person_stop
                               /odom ────────►   person_world:    Tracks im odom-System
                                                                 + Map of Dynamics
                                                 crossing_watch:  Kreuzungen, Durchgänge,
                                                                 Lücken je Richtung
                                                 gap_check:       Modus, „darf ich fahren?“
                                                 shared_stretch:  gemeinsames Stück, Fahrplan
                                                 crossing_fsm:    FAHREN / ANFAHREN /
                                                                 BEOBACHTEN / ÜBERQUEREN,
                                                                 Notstopp
                                                       │ /cmd_vel
                                                       ▼
                                                TurtleBot3 in Gazebo
```

**Grundprinzip:** `person_stop` sitzt zwischen Spurfolge und Roboter. Die Spurfolge
entscheidet, **wohin** gefahren wird, `person_stop` entscheidet, **wie schnell**: Es begrenzt
die Geschwindigkeit der Spurfolge und skaliert die Drehrate mit, damit die Kurve gleich
bleibt. Einzige Ausnahme: Hat ein gemeinsames Stück kein Fenster (4.9), bittet
`person_stop` die Spurfolge über `/person_stop/turn_around` umzudrehen.

Für Fahrentscheidungen werden nur die Kamera und die Radodometrie (`/odom`) benutzt, nicht
die Pose aus der Simulation und kein Lidar.

## 2. Dateien

| Datei | Aufgabe |
|---|---|
| [person_detector_node.py](dl_autonomous_driving/person_detector_node.py) | Node `person_detector`: Kamerabild → Personenboxen + Bodenposition |
| [yolo_person_detector.py](dl_autonomous_driving/yolo_person_detector.py) | YOLO-Hülle, nur Klasse „person“ |
| [ground_projection.py](dl_autonomous_driving/ground_projection.py) | Pixel → Punkt auf dem Boden (Lochkamera, Neigung ausgeglichen) |
| [person_stop_node.py](dl_autonomous_driving/person_stop_node.py) | Node `person_stop`: Geschwindigkeit an Kreuzungen begrenzen |
| [person_world.py](dl_autonomous_driving/person_world.py) | Detektionen → Bodenpositionen → Tracks → Map of Dynamics |
| [odometry.py](dl_autonomous_driving/odometry.py) | `Pose2D`, Puffer für Posen zu vergangenen Zeitpunkten |
| [camera_model.py](dl_autonomous_driving/camera_model.py) | Detektion → Bodenposition + Unsicherheit, Sichtfeld |
| [person_tracker.py](dl_autonomous_driving/person_tracker.py) | Kalman-Tracking der Personen |
| [map_of_dynamics.py](dl_autonomous_driving/map_of_dynamics.py) | Laufwege, Richtungen, Takt, Pausen, Rückkehrzeiten, **Lücken** je Kreuzung |
| [crossing_watch.py](dl_autonomous_driving/crossing_watch.py) | Kreuzungen des Wegs, Durchgänge, Lücken lernen |
| [gap_check.py](dl_autonomous_driving/gap_check.py) | Fahrzeit des Roboters (gelernt), Modi, Entscheidung |
| [shared_stretch.py](dl_autonomous_driving/shared_stretch.py) | Gemeinsames Stück: Wegstück, auf dem Personen entlang gehen; Fahrplan, Fenster |
| [crossing_fsm.py](dl_autonomous_driving/crossing_fsm.py) | Zustandsautomat, Haltepunkte, Notstopp, Detektor-Ausfall |
| [mod_ros.py](dl_autonomous_driving/mod_ros.py) | Karte speichern/laden, Heatmap und Marker für RViz |
| [visualization.py](dl_autonomous_driving/visualization.py) | Debug-Bild des Detectors, STOP/DRIVE-Statusbild |
| `config/*.yaml` | Parameter **mit Begründung** jedes Werts |
| `launch/*.launch.py` | Gesamtsystem, Personenerkennung allein |

Die Logik steckt in reinen Python-Modulen ohne ROS. Die Nodes verbinden sie nur mit den
Topics.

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

## 4. person_stop: Kreuzungen beobachten und queren

### 4.1 Ablauf

```
             Person kreuzt den Weg voraus
             oder gelernte Kreuzung voraus
   FAHREN ─────────────────────────────────► ANFAHREN ── zum Beobachtungs- bzw. Haltepunkt
     ▲                                          │
     │                                          ▼
     │  Heck aus der Zone                   BEOBACHTEN  steht, lernt, prüft jeden Takt
     └────────────── ÜBERQUEREN ◄────────── „Lücke groß genug?“
                     volle Geschwindigkeit
```

| Zustand | Was der Roboter tut | Wechsel |
|---|---|---|
| **FAHREN** | folgt der Spur | eine Person läuft quer über den Weg voraus, oder die Karte kennt dort eine Kreuzung, über die in den letzten 40 s jemand ging → ANFAHREN |
| **ANFAHREN** | fährt zum Stopppunkt (der letzte Meter mit 0,12 m/s) und bremst dort | Lücke groß genug → ÜBERQUEREN |
| **BEOBACHTEN** | steht am Stopppunkt, lernt weiter | Lücke groß genug → ÜBERQUEREN |
| **ÜBERQUEREN** | fährt mit der Geschwindigkeit der Spurfolge | Heck hat die Zone verlassen → FAHREN |

Steht der Roboter schon in der Zone (eine Person wurde spät gesehen), bleibt er nicht auf der
Laufline stehen, sondern fährt rüber, sobald der Notstopp es zulässt.

**Nie auf einem anderen Laufweg warten** (`_free_stop`): Liegt der Stopppunkt auf einem
anderen Laufweg (Zellen der Karte, die mind. zweimal begangen wurden, z.B. an der Ecke des
Rundgangs), hält der Roboter schon davor. Steht er bereits darauf, fährt er weiter. Dreht er
unterwegs um, wird der Rückweg neu geprüft.

**Wegende und Drehen auf der Stelle:** Dreht sich die Spurfolge auf der Stelle oder ist ihr Weg
nur noch 15 cm lang (vor einer Wand), entscheidet der Roboter nichts über Übergänge, nur der
Notstopp gilt; danach wird neu geprüft. Ein Übergang hinter dem Wegende zählt nicht. Sonst
wartet der Roboter kurz vor dem Umdrehen auf eine Laufline, zu der er gar nicht fährt, und die
Spurfolge kommt nie zum Drehen. Auch beim Warten darf er sich auf der Stelle drehen, außer bei
Notstopp oder stummem Detektor.

**Übergang ohne gelernte Lücke:** An einer Ecke sieht die Kamera die Person oft im Übergang,
aber nie über die ganze Laufline, und es wird keine Lücke gelernt. Dann entscheidet, wie lange
der Übergang zwischen zwei Besuchen frei war (kürzeste von mind. 2 Zeiten).

**Zwei Stopppunkte** (Abstand Roboterfront zur Laufline):

- **Beobachtungspunkt** (`watch_distance` 0,9 m), solange die Kreuzung gelernt wird. Die
  Kamera sieht dort etwa ±0,5 m um den Weg, und die Füße sind im Bild. Bei 0,5 m verpasste
  sie die meisten Durchgänge, und der Roboter blieb im LERNEN hängen. Bei 1,2 m kann vor der
  Kreuzung noch eine Kurve der Spur liegen: Der Roboter steht dann schräg, die Laufline liegt
  außerhalb des Bilds, und er wartet für immer auf den ersten Durchgang. Näher dran
  zeigt er schon auf die Kreuzung.
- **Haltepunkt** (`hold_distance` 0,55 m), sobald ein Zeitfenster gelernt ist. Von hier ist
  der Weg über die Kreuzung kurz genug (etwa 5,4 s) für die lange Lücke der Pendlerin
  (etwa 8,4 s). Die Kamera sieht hier nur etwa ±0,26 m.

### 4.2 Von der Detektion zur Spur (`person_world.py`)

1. **Pose zum Bildzeitpunkt** (`odometry.py`): Die Detektion gehört zum Zeitstempel des
   Kamerabilds. Die Roboterpose wird für diesen Zeitpunkt aus der Odometrie interpoliert.
2. **Bodenposition und Unsicherheit** (`camera_model.py`): Der Fußpunkt (Kamerasystem) wird
   ins `odom`-System umgerechnet. Die Unsicherheit wächst nach vorn mit dem Quadrat der
   Entfernung.
3. **Tracking** (`person_tracker.py`): Kalman-Filter mit konstanter Geschwindigkeit je
   Person, im `odom`-System. Spuren außer Sicht werden 3 s weiter vorhergesagt.
4. **Map of Dynamics** (`map_of_dynamics.py`): lernt aus bestätigten, gemessenen Spuren,
   wo, in welche Richtung und in welchem Takt Personen gehen, wo sie wie lange pausieren
   und wann sie zurückkommen. Neue Spuren starten mit der typischen Geschwindigkeit ihrer
   Zelle.

### 4.3 Kreuzungen finden (`crossing_watch.py`)

Eine Kreuzung ist ein Punkt auf dem Weg der Spurfolge (`/lane/path`) mit der Wegrichtung
dort. Sie entsteht

- **live:** Eine bestätigte Spur läuft (von 1 s zurück bis 4 s voraus) unter mehr als 45°
  bis auf 0,45 m an den Weg heran, mindestens 0,5 m vor dem Roboter (Front + halbe
  Zonenbreite). Wer direkt am oder hinter dem Roboter kreuzt, ist Sache des Notstopps.
- **aus der Karte:** `MapOfDynamics.crossings()` meldet dort eine Querung.

Ab dann liegt sie fest im `odom`-System. Aus einer fernen, verrauschten Spur liegt sie oft
0,5 m daneben. Deshalb **korrigiert jeder Durchgang ihre Lage** entlang des Wegs (um
`refine_rate` × Versatz), außer während der Roboter quert. Zwei Kreuzungen, die dabei
näher als 0,75 m zusammenrücken, werden zusammengeführt.

### 4.4 Durchgänge und Lücken

Ein **Durchgang** ist ein Vorzeichenwechsel des seitlichen Abstands einer Spur zur
Kreuzung, höchstens 1 m entlang des Wegs vom Kreuzungspunkt. Er braucht zwei Detektionen
derselben Spur auf beiden Seiten und mindestens 0,3 m/s. **Übergabe:** Am Beobachtungs- und
Haltepunkt liegen ihre Füße unter dem Bild; der Detector verliert sie mitten auf dem Weg
für bis zu 0,45 s, und der Tracker beginnt auf der anderen Seite eine neue Spur. Eine Spur,
die höchstens 0,7 s vorher höchstens 1 m entfernt auf der anderen Seite verloren ging, ist
dieselbe Person: ein Durchgang (Geschwindigkeit = Weg / Zeit). Ohne das wurde in Gazebo nur
eine Richtung der Pendlerin erkannt und nie eine Lücke gelernt. Die Richtung ist „nach links“
oder „nach rechts“, gesehen in Fahrtrichtung bei der Anlage der Kreuzung.

Eine **Lücke** ist die Zeit von einem Durchgang in eine Richtung bis zum nächsten Durchgang
(egal wer, egal wohin). Sie ist genau die Zeit, die der Roboter nach so einem Durchgang hat.
Lücken werden in der Map of Dynamics gespeichert (`record_gap`, je Zelle und
Richtungsklasse, mit der Karte gesichert), aber **nur**, wenn die Kamera zwischen beiden
Durchgängen ununterbrochen den Streifen ±0,2 m um den Weg gesehen hat. Ein verpasster
Durchgang ließe die Lücke länger erscheinen, als sie ist, und der Roboter würde in die
zurückkehrende Person fahren. Eine Pause von mehr als 0,6 s zwischen zwei
Detektionsnachrichten unterbricht die Beobachtung ebenfalls.

Für die **Entscheidung** braucht es diese lückenlose Sicht nicht: Jeder spätere Durchgang
kommt frühestens die kürzeste gelernte Lücke nach dem letzten.

**Takt-Regel:** Eine Lücke mit unterbrochener Sicht wird nicht verworfen, sondern je Richtung
als „unsicher“ gemerkt. Sie zählt mit, sobald es eine sichere Lücke in dieser Richtung gibt
und sie höchstens `takt_tolerance` (1 s) länger ist als die kürzeste sichere. Kürzere zählen
immer, denn die echte Lücke war höchstens so lang. Ein in jeder Sichtpause verpasster
Durchgang müsste jede Runde genau in die Pause fallen; deutlich längere Lücken bleiben
deshalb draußen. So lernt der Roboter auch dort weiter, wo die Kamera nicht den ganzen
Streifen sieht (Haltepunkt).

### 4.5 Fahrzeit des Roboters (`gap_check.RobotTiming`)

```
T_rüber = Strecke / v_max + Beschleunigungsrampe + Zusatzzeit
```

Die Strecke reicht bis das **Heck** die Zone (0,45 m hinter der Laufline) verlassen hat. Die
**Zusatzzeit** wird bei jeder Überquerung gemessen (Startbefehl bis Heck aus der Zone, per
Odometrie). Sie deckt ab, dass zwischen Befehl und Bewegung Zeit vergeht. **Kurven** zählen
als längere Strecke (`drive_effort`): Die Spurfolge fährt dort nur
`v_max / (1 + curve_slowdown · |Krümmung|)`, gemessen 0,14–0,17 statt 0,22 m/s. In der
Zusatzzeit darf das nicht stecken: Nach zwei Überquerungen in einer Kurve wäre das knappe
Fenster der Pendlerin sonst um 0,1–0,3 s zu kurz, und der Roboter führe nie los. An Kreuzungen zählt der Median der
letzten 8 Werte (ein Ausreißer aus einer Kurve würde sonst ein knappes Fenster dauerhaft
sperren), auf gemeinsamen Stücken (4.9) der größte; bis zur ersten Messung gilt
`initial_extra` (0,5 s). Wird eine Überquerung durch einen Notstopp unterbrochen, zählt
sie nicht.

Die **Bildverzögerung** steckt automatisch in der Rechnung: Durchgänge tragen den
Zeitstempel des Kamerabilds, „seit dem Durchgang“ wird gegen die aktuelle Zeit gerechnet.
Für die Modus-Einteilung wird sie zusätzlich gemessen (größte der letzten 30 Verzögerungen).

### 4.6 Entscheidung (`gap_check.decide`)

Fahren, wenn die Person nicht zurück sein kann, bevor der Roboter durch ist:

```
verbleibend = kürzeste Lücke nach einem Durchgang in dieser Richtung
              − Zeit seit diesem Durchgang − Eintrittszeit der Person in die Zone
fahren, wenn verbleibend ≥ T_rüber + time_buffer (0,5 s)
```

Geprüft wird in dieser Reihenfolge:

1. **Person in der Zone** (±0,45 m um den Weg) → warten.
2. **Person wird in die Zone laufen**, bevor der Roboter durch ist (Vorhersage mit
   konstanter Geschwindigkeit), oder eine neue Person mit noch unbekannter Richtung ist nah
   genug → warten.
3. **Ungenutzt:** seit 40 s kein Durchgang und niemand im Umkreis von 4 m → fahren. Wer
   näher als `activity_radius` (0,75 m) am Kreuzungspunkt gesehen wird, zählt auch ohne
   Durchgang als Benutzung (z. B. jemand, der in die Zone geht und umdreht).
4. **Noch kein Durchgang gesehen** → warten.
5. **Person weit genug weg:** Die Person des letzten Durchgangs ist im Bild, neben dem
   Weg (|seitlich| ≥ 0,45 m), geht weg und könnte selbst bei sofortiger Umkehr nicht
   rechtzeitig zurück sein → fahren (ohne Lernen). Gemessen wird der Abstand zur Zone
   **entlang ihres eigenen Wegs**, also auch, wenn sie schräg weggeht
   (√(max(|längs| − 1 m, 0)² + (|seitlich| − 0,45 m)²) / max(ihre Geschwindigkeit, 1 m/s)).
6. **Gelernte Lücke:** weniger als `min_returns` (2) Lücken in dieser Richtung → lernen;
   sonst die Formel oben.

Warten nach einem Durchgang macht die Lage nicht sicherer, sondern verkürzt das Fenster.
Deshalb fährt der Roboter im Modus WENIG ZEIT **sofort**, sobald die Person den Weg
verlassen hat.

### 4.7 Modi

Je Kreuzung und Laufrichtung wird der Spielraum vom Haltepunkt aus berechnet:

```
Spielraum(d) = kürzeste Lücke nach Richtung d − Zeit der Person in der Zone (rein + raus)
               − Bildverzögerung − T_rüber vom Haltepunkt − time_buffer
```

| Modus | Bedingung | Verhalten |
|---|---|---|
| **LERNEN** | noch keine Richtung gelernt | am Beobachtungspunkt warten und lernen |
| **VIEL ZEIT** | jede gesehene Richtung hat Spielraum ≥ 3 s | warten, bis die Person wieder weg ist (Zone 1 s frei), dann fahren |
| **WENIG ZEIT** | nur manche Richtungen haben Spielraum ≥ 0 | auf einen Durchgang in so eine Richtung warten (Richtung der langen Pause), dann sofort fahren |
| **KEIN FENSTER** | alle Richtungen gelernt, keine reicht | am Beobachtungspunkt warten |
| **UNGENUTZT** | seit 40 s kein Durchgang, niemand im Umkreis von 4 m und niemand näher als 0,75 m am Kreuzungspunkt gesehen | rüberfahren |

Von VIEL nach WENIG wechselt der Modus sofort (vorsichtiger), zurück erst mit 0,5 s mehr
Spielraum. `gap.modus: viel | wenig` erzwingt einen Modus, sobald ein Fenster gelernt ist
(zum Ausprobieren). Die Sicherheitsformel aus 4.6 gilt in jedem Modus.

**Beispiel Pendlerin** (Spur bei y = −4): Sie geht nach rechts (Richtung y = −6, Pause
5,4 s) und ist nach etwa 8,4 s wieder da, nach links (y = −2,5, Pause 1,4 s) schon nach
etwa 3,6 s. Vom Haltepunkt braucht der Roboter etwa 5,4 s + Zusatzzeit. Ergebnis: WENIG
ZEIT, Losfahren nur direkt nach einem Durchgang nach rechts. **Rundgängerin:** einmal je
18 s, eine Richtung → VIEL ZEIT.

### 4.8 Notstopp und Detektor-Ausfall

- **Notstopp**, unabhängig vom Zustand: Eine Person wird innerhalb von 0,8 s im Korridor
  0,6 m vor der Roboterfront (±0,45 m) vorhergesagt → anhalten. Neue Personen mit
  unbekannter Richtung laufen in der Vorhersage mit 1,35 m/s direkt auf den Weg zu.
  Weiterfahrt 0,3 s nach dem letzten Konflikt. Eine Überquerung startet nicht, solange der
  Notstopp hält.
- **Detektor schweigt** länger als 3 s (auch vor der ersten Detektion) → anhalten.

### 4.9 Gemeinsames Stück (`shared_stretch.py`)

Eine Kreuzung wird **quer** begangen. Auf einem **gemeinsamen Stück** gehen Personen
**entlang** des Robotwegs, z. B. die Rundgängerin, wenn eine Seite ihres Quadrats auf der
Spur liegt: Sie kommt von der Seite, biegt an der Ecke auf die Spur ein, geht 4 m mit und
biegt wieder ab. Sie ist 4–5-mal so schnell wie der Roboter und holt ihn von hinten ein,
wo die Kamera nichts sieht. Deshalb gilt dort:

- **Nie auf dem Stück anhalten.** Der Roboter hält davor (Beobachtungs- bzw. Haltepunkt wie
  bei Kreuzungen, zum Lernen aber 1,2 m: `stretch.watch_distance`) und fährt nur hinein,
  wenn er wieder draußen ist, bevor jemand an seiner Stelle sein kann. Ist er drin, begrenzt nur noch der Notstopp die Geschwindigkeit;
  Kreuzungen auf dem Stück (z. B. die Ecke) sind Teil davon und kein eigenes Ziel.
- **Erkennen:** Wegpunkte (Weg der Spurfolge, um 3 m geradeaus verlängert), deren Zellen in
  den letzten 40 s von jemandem in Wegrichtung (±45°, beide Richtungen) begangen wurden,
  und zwar **überwiegend** (mindestens die Hälfte der Durchgänge der Zelle), oder auf denen
  gerade jemand entlang geht (Spur mit mindestens 5 Detektionen). Ohne die Mehrheitsregel
  wurde in Gazebo die Kreuzung der Pendlerin wegen einer einzigen verrauschten
  Geschwindigkeit zum Stück, und der Roboter fuhr ohne gelernte Lücke rüber. Ein Stück,
  das nur aus einer gerade gesehenen Person besteht, lässt ihn nur warten. Abschnitte ab 1 m Länge (Lücken bis 0,5 m
  überbrückt) sind ein Stück.
- **Fahrplan:** Jede Zelle auf dem Weg des Roboters bis zum Ende des Stücks, über die in
  den letzten 40 s jemand ging (in jeder Richtung, also auch die Ecke, an der sie von der
  Seite kommt), wird wieder erwartet: eine **Periode** nach ihrem letzten Durchgang. Die
  Periode ist das kürzeste gelernte Intervall in den Zellen des Stücks (eine Person, ein
  Takt); Intervalle unter 4 s sind dieselbe Person, die in einer Zelle umbiegt. Eine
  überfällige Zelle kann jederzeit begangen werden, außer die Runde, in der sie dran war,
  ist schon ohne sie über das Stück gegangen.
- **Fenster:** Losfahren jetzt geht, wenn bei jedem erwarteten Durchgang (±1 s) der
  Roboterkörper entlang des Wegs mindestens 0,75 m entfernt ist, bis sein Heck das Stück
  verlassen hat (Fahrzeit wie in 4.5). Sonst wird in 0,5-s-Schritten eine Periode lang ein
  späterer Start gesucht: `Stück: Person bei 2.9 m in 6.0 s, Fenster in 8.5 s` (WENIG ZEIT).
- **Kein Fenster:** Geht kein Start innerhalb einer Periode, kommt der Roboter dort nie
  sicher durch (KEIN FENSTER), z. B. 4 m Stück, die er in über 20 s fährt, bei einer
  Person alle 18 s. Nach 2 s am Stopppunkt veröffentlicht `person_stop`
  `/person_stop/turn_around` (höchstens alle 30 s). Die Spurfolge dreht sich auf der Stelle
  um 180° und folgt der Spur zurück. 10 s lang lässt `person_stop` dafür die Drehrate
  der Spurfolge bei stehendem Roboter durch (Notstopp und Detektor-Ausfall halten weiter).
- **Noch kein Takt** (nur ein Durchgang gesehen) → LERNEN am Beobachtungspunkt. **Jemand
  geht gerade auf dem Stück** auf den Roboter zu oder langsamer als der Roboter → warten.

---

## 5. Statusbild und RViz

`/person_stop/status_image` (im Gesamtsystem in `rqt_image_view`): Detector-Bild mit
Personenboxen, oben links rotes **STOP** oder grünes **DRIVE**, unten Zustand und Modus,
Grund (z. B. `Lücke nach rechts: 7.3 s >= 6.7 s`), gelernte Zusatzzeit und Bildverzögerung.

In RViz (Fixed Frame `odom`, Konfiguration `warehouse_world/config/turtlebot_camera.rviz`):

| Topic | Anzeige |
|---|---|
| `/map_of_dynamics/grid` | Heatmap der Durchgänge je Zelle |
| `/map_of_dynamics/arrows` | Hauptlaufrichtung je Zelle, Pausenorte mit Dauer |
| `/person_stop/crossings` | Zone jeder Kreuzung (Farbe = Modus: gelb LERNEN, grün VIEL ZEIT, orange WENIG ZEIT, rot KEIN FENSTER, grau UNGENUTZT), gelernte Lücken je Richtung, roter Punkt = Stopppunkt, violettes Band = gemeinsames Stück |

Die Konsole meldet jeden Zustandswechsel, jeden Durchgang mit den gelernten Lücken, jede
gelernte Pause und jede gemessene Überquerung.

---

## 6. Starten

```bash
source setup_env.sh

# Gesamtsystem: Simulation, Personenerkennung, Linienerkennung, Spurfolge, person_stop
ros2 launch dl_autonomous_driving autonomous_driving.launch.py
ros2 launch dl_autonomous_driving autonomous_driving.launch.py seed:=42 rviz:=false
ros2 launch dl_autonomous_driving autonomous_driving.launch.py load_map:=true
ros2 launch dl_autonomous_driving autonomous_driving.launch.py --show-args

# Nur Simulation + Personenerkennung
ros2 launch dl_autonomous_driving person_detection.launch.py
```

`autonomous_driving.launch.py` bindet `person_detection.launch.py` (Simulation +
`person_detector`) und `yellow_line_unet/spur_folgen.launch.py` ein; in der Spurfolge wird
`/cmd_vel` auf `/cmd_vel_lane` umgeleitet. Alle Argumente der eingebundenen Dateien lassen
sich setzen (z. B. `seed:=42` für reproduzierbare Abzweigungen, `v_max:=0.15`, `drive:=false`,
`start_sim:=false`, `rviz:=false`).

| Argument | Standard | Bedeutung |
|---|---|---|
| `mod_params_file` | `config/map_of_dynamics.yaml` | Map of Dynamics, Tracker, Kamera |
| `stop_params_file` | `config/person_stop.yaml` | Kreuzungslogik |
| `load_map` | false | gespeicherte Karte weiterverwenden (nur bei gleicher Startpose) |
| `show_status` | true | Statusfenster |
| `show_lane_debug` | true | Draufsicht der Spurfolge |

Alle Nodes dieses Pakets laufen mit `use_sim_time: true`.

## 7. Parameter

Jeder Wert ist in der YAML-Datei begründet.

**`config/map_of_dynamics.yaml`** (Schlüssel `/**`, gelesen von `person_stop`):
Abschnitte `mod` (Karte, Speicherdatei
`~/.ros/dl_autonomous_driving/map_of_dynamics.json`), `tracker` und `camera`.

**`config/person_stop.yaml`**

| Gruppe | Parameter | Wert |
|---|---|---|
| | `path_topic`, `path_timeout` | `/lane/path`, 1.0 s |
| `stop` | `v_max`, `accel` | 0.22 m/s, 0.5 m/s² |
| | `approach_speed`, `slow_distance` | 0.12 m/s, 1.0 m |
| | `detect_distance` | 3.0 m |
| | `robot_front`, `robot_rear` | 0.038 m, 0.102 m |
| | `hold_distance`, `watch_distance`, `stop_tolerance` | 0.55 m, 0.9 m, 0.03 m |
| | `on_path_tolerance` | 0.5 m |
| | `corridor_length`, `corridor_horizon`, `release_delay` | 0.6 m, 0.8 s, 0.3 s |
| | `detection_timeout` | 3.0 s |
| | `crossing_angle`, `approach_speed_person` | 45°, 1.35 m/s |
| | `initial_extra`, `curve_slowdown` | 0.5 s, 0.5 |
| `gap` | `time_buffer`, `min_returns` | 0.5 s, 2 |
| | `spielraum_viel`, `hysterese`, `bestaetigung_viel` | 3.0 s, 0.5 s, 1.0 s |
| | `modus` | `auto` |
| | `inactive_time`, `near_radius`, `approach_speed` | 40 s, 4.0 m, 1.35 m/s |
| `watch` | `half_width`, `pass_reach`, `min_gap`, `max_gap` | 0.45 m, 1.0 m, 0.5 s, 30 s |
| | `max_frame_gap`, `view_half_width` | 0.6 s, 0.2 m |
| | `pass_min_hits`, `min_pass_speed` | 2, 0.3 m/s |
| | `match_radius`, `forget_time`, `gap_radius`, `refine_rate` | 0.75 m, 10 s, 0.5 m, 0.5 |
| | `takt_tolerance`, `activity_radius` | 1.0 s, 0.75 m |
| | `handover_time`, `handover_radius` | 0.7 s, 1.0 m |
| `stretch` | `along_angle`, `min_passes`, `radius` | 45°, 0.5, 0.3 m |
| | `along_share`, `live_min_hits` | 0.5, 5 |
| | `min_length`, `bridge`, `active_time`, `extend`, `watch_distance` | 1.0 m, 0.5 m, 40 s, 3.0 m, 1.2 m |
| | `min_period`, `clearance`, `time_buffer`, `window_step` | 4.0 s, 0.75 m, 1.0 s, 0.5 s |
| | `turn_wait`, `turn_again` | 2.0 s, 30 s |

**`config/person_detector.yaml`**: siehe Abschnitt 3.

## 8. Topics

| Topic | Typ | Von → An |
|---|---|---|
| `/camera/image_raw` | `sensor_msgs/Image` | Gazebo → person_detector |
| `/camera/camera_info` | `sensor_msgs/CameraInfo` | Gazebo → person_detector, person_stop |
| `/person_detector/detections` | `vision_msgs/Detection2DArray` | person_detector → person_stop, spur_folgen (Verdeckung) |
| `/person_detector/debug_image` | `sensor_msgs/Image` | person_detector → person_stop (Statusbild) |
| `/odom` | `nav_msgs/Odometry` | Gazebo → person_stop |
| `/cmd_vel_lane` | `geometry_msgs/TwistStamped` | spur_folgen → person_stop |
| `/lane/path` | `nav_msgs/Path` (`odom`) | spur_folgen → person_stop |
| `/cmd_vel` | `geometry_msgs/TwistStamped` | person_stop → Roboter |
| `/person_stop/stop` | `std_msgs/Bool` | person_stop (true = gehalten) |
| `/person_stop/state` | `std_msgs/String` | person_stop: `ZUSTAND \| Modus \| Grund` |
| `/person_stop/status_image` | `sensor_msgs/Image` | person_stop → rqt_image_view |
| `/person_stop/crossings` | `visualization_msgs/MarkerArray` | person_stop → RViz |
| `/person_stop/turn_around` | `std_msgs/Bool` | person_stop → spur_folgen (gemeinsames Stück ohne Fenster: umdrehen) |
| `/map_of_dynamics/grid` | `nav_msgs/OccupancyGrid` | person_stop → RViz |
| `/map_of_dynamics/arrows` | `visualization_msgs/MarkerArray` | person_stop → RViz |

## 9. Modelle

| Datei | Verwendet von | Herkunft |
|---|---|---|
| `yolo11s.pt` | `person_detector` | COCO-vortrainiert, von `install.sh` heruntergeladen |

Alle `.pt`-Dateien in `models/` werden beim `colcon build` nach `share/` installiert. Ein
reiner Dateiname im Parameter `model` wird dort gesucht.

## 10. Ergebnisse der Szenario-Simulation

Während der Entwicklung wurde die Logik in einer kinematischen Szenario-Simulation geprüft
(Roboter, Personen mit den Wegpunkten aus `warehouse.world`, 60°-Kamera mit 7 Hz, Rauschen
und Aussetzern). Sie ist nicht Teil der Abgabe.

Dort bleibt zwischen Roboter und Person immer mindestens 0,28 m (Pendlerin 0,28–0,45 m,
Rundgängerin 0,29–0,40 m; der kleinste Wert, während der Roboter am Beobachtungspunkt steht
und sie vor ihm vorbeigeht). Auf gemeinsamen Stücken sind es 0,94–2,14 m.

Die Messungen in der vollständigen Gazebo-Simulation stehen in der
[Haupt-README](../../README.md), Abschnitt 8.

## 11. Grenzen und offene Punkte

- **Kontakte in Gazebo:** Anders als in der Szenario-Simulation kam es in den gemessenen
  Gazebo-Läufen noch zu Berührungen mit Personen (Haupt-README, Abschnitt 8).
- **Sicht am Haltepunkt:** Dort sieht die Kamera nur ±0,26 m um den Weg. Ein Durchgang mit
  1,35 m/s liegt in etwa 2–3 Bildern. Verpasst der Detector beide, startet der Roboter in
  diesem Zyklus nicht (sicher), lernt aber dort auch nichts.
- **Unbekanntes Verhalten am Anfang:** Bis zwei Lücken je Richtung gelernt sind, wartet der
  Roboter. In der Szenario-Simulation fährt er bei der Pendlerin 26–35 s nach dem Start
  rüber, mit gespeicherter Karte (`load_map:=true`, gleiche Startpose) nach 23–32 s.
- **Gemeinsames Stück der Rundgängerin** (Start bei (8,5; 4), Ecke (4; 4)): 4 m in ihre
  Richtung, sie kommt alle 18 s, der Roboter bräuchte über 20 s. Dort gibt es kein
  Fenster; der Roboter dreht um. Durchfahren ginge nur mit mehr als etwa 0,3 m/s.
- **Hinter dem Roboter** sieht die Kamera nichts. Auf einem gemeinsamen Stück schützt nur
  der gelernte Fahrplan. Weicht eine Person vom Takt ab (deutlich schneller als sonst),
  merkt der Roboter es nicht.
- **Personen von der Seite** außerhalb des 60°-Bildwinkels sieht die Kamera erst spät; dann
  greift der Notstopp.
- **Karte im `odom`-System:** passt nur bei gleicher Startpose.
- `MapOfDynamics` enthält noch Abfragen der früheren Geschwindigkeitsplanung
  (`CrossingMemory`, `hold_start`, `expected_return`, `leaver_return`, `expected_pass`). Die
  neue Logik nutzt davon nur `crossings()`.
