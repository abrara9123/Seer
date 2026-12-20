# Seer

Seer is an assistive camera prototype for iPhone and Mac. It reads visible text aloud and announces newly detected objects with their direction relative to the camera.

Object detection and text recognition run on the device. Seer starts quietly, then gives one short alert at a time with at least five seconds between the end of speech and the next automatic alert.

| Platform | What you can try |
| --- | --- |
| **iPhone** | Rear camera, spoken object alerts, Pause and Resume, and Read Text. |
| **iOS Simulator** | A sample scene for trying the interface and voice controls. |
| **Mac** | Webcam detection, offline text reading, relative depth estimates, and optional ChatGPT scene descriptions. |

## Try it on iPhone

Open [Seer.xcodeproj](ios/Seer.xcodeproj) in Xcode and choose an iPhone simulator to try the sample scene. For live detection, follow the [model setup and iPhone instructions](ios/README.md).

## Run it on Mac

Install Xcode Command Line Tools, CMake 3.20 or newer, OpenCV, and Python. With Homebrew:

```sh
xcode-select --install
brew install cmake opencv python
```

From the repository root, prepare the local models on your first run:

```sh
python3 -m venv .model-tools
.model-tools/bin/python3 -m pip install -r requirements/models.txt
.model-tools/bin/python3 tools/models/prepare_objects365.py --variant l
.model-tools/bin/python3 tools/models/prepare_depth.py
```

Build and run from the same directory. Allow camera access when prompted.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
./build/VisionAssist
```

With the camera window focused, press **R** to read text, **D** for relative depth, **V** to toggle the depth preview, **M** to toggle the change mask, or **Esc** to quit. **Space** requests a ChatGPT description after [optional setup](docs/CHATGPT.md).

In CLion, use the repository root as the working directory. Camera, detection, and audio options are in [config/default.txt](config/default.txt). Use `--config path/to/settings.txt` to load different settings.

## Code map

| Area | Start here |
| --- | --- |
| iPhone | [SeerApp.swift](ios/Seer/SeerApp.swift) for the interface, [LiveCamera.swift](ios/Seer/LiveCamera.swift) for camera and text capture, [ObjectDetector.swift](ios/Seer/ObjectDetector.swift) for model inference, and [ObjectPresence.swift](ios/Seer/ObjectPresence.swift) for deciding what's new. |
| Mac | [VisionApplication.cpp](src/app/VisionApplication.cpp) for the camera loop, with matching headers in [include/visionassist](include/visionassist). |
| Models | [Model tools](tools/models) prepare YOLO26 Large Objects365 for detection and YOLO26 Nano Depth for Mac depth estimates. The iPhone detector uses Core ML. |
| Development | [Architecture guide](docs/ARCHITECTURE.md), [tests](tests), and the [source packager](tools/package_source.py). |

```sh
ctest --test-dir build --output-on-failure
PYTHONPATH=python .venv/bin/python3 -m unittest discover -s tests/python -v
python3 tools/package_source.py --output dist/VisionAssist-source.zip
```

The packager checks for credentials and leaves local model weights, settings, camera captures, and build files out of the archive. See [Ultralytics model licensing](https://www.ultralytics.com/license) before redistributing weights.

Seer is a prototype. Object labels and directions can be wrong, and Mac depth gives relative estimates. Use controlled conditions when evaluating it as an assistive tool.
