# Application Android SEC 559 : mise en place pas a pas

## A. Preparer les fichiers cote Python (une fois)
1. `python scripts\convertir_tflite.py --nom A_seul`      -> models\A_seul_float32.tflite et models\app_config.json
2. `python scripts\creer_video_demo.py`                    -> data\stego\demo_app\ (4 videos + LISEZ-MOI.txt avec la cle)
3. Copiez le dossier `data\stego\demo_app` sur le telephone (cable USB, dossier Movies ou Download).

## B. Creer le projet dans Android Studio
1. File > New > New Project > **Empty Views Activity** (pas "Empty Activity" : c'est Compose).
2. Name : `Stegano` | **Package name : `com.sec559.stegano`** | Language : Kotlin | Minimum SDK : API 26 | Build config : Kotlin DSL. Finish, et attendez la fin du "Gradle sync" (plusieurs minutes la 1re fois).

## C. Ajouter les fichiers (Explorateur Windows, dans le dossier du projet)
| Fichier | Destination (dans le projet) |
|---|---|
| `MainActivity.kt` (remplace l'existant) | `app\src\main\java\com\sec559\stegano\` |
| `Sec559Core.java` | `app\src\main\java\com\sec559\stegano\` |
| `activity_main.xml` (remplace l'existant) | `app\src\main\res\layout\` |
| `A_seul_float32.tflite` et `app_config.json` | `app\src\main\assets\` (creez le dossier `assets` s'il n'existe pas) |

Puis ouvrez `app\build.gradle.kts` et ajoutez la dependance (voir dependance_gradle.txt), puis **Sync Now**.

## D. Lancer
Branchez le telephone (debogage USB active), choisissez-le en haut, cliquez sur le triangle vert (Run).
Dans l'application : *Choisir une video* > `demo_stego_hevc.mp4` (ou `.webm`) > saisissez la cle du fichier LISEZ-MOI.txt > *Analyser*.
Attendu : "MESSAGE PROBABLEMENT CACHE", taux et taille estimes, puis le message extrait. Avec `demo_propre_...` : "aucun message detecte".

## E. Si ca ne marche pas (envoyez-moi le texte exact de l'erreur)
- *Unresolved reference: R* ou `Sec559Core` : le nom de package n'est pas `com.sec559.stegano`.
- *Unresolved reference: Interpreter* : la dependance n'est pas synchronisee (Sync Now) ou testez la version 1.4.1.
- "Le decodeur ne fournit pas le plan Y brut" ou extraction qui echoue alors que le score de detection est bon : le telephone ne restitue pas exactement les pixels ; dites-le-moi, j'ajouterai l'import d'une suite d'images PNG.
- "Video trop petite" : la video doit faire au moins 352 x 288.
