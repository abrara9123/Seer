# Seer for iPhone

Open `Seer.xcodeproj` in Xcode. Choose the Seer scheme, select your iPhone,
and choose your development team in Signing & Capabilities. Run the app and
allow camera access. The simulator uses the illustrated demo scene.

The phone uses the bundled YOLO26 Large Objects365 Core ML model and Apple
Vision text recognition. The first successful detection quietly establishes
what is already visible. New objects can trigger one short callout, with five
seconds of quiet after speech finishes. Pause keeps the preview visible.
Read Text captures the next available camera frame and reads recognized text.

Fresh source downloads include the labels and Xcode project. Before running
live object detection on an iPhone, prepare the Core ML model below. You can
run the Simulator demo without this step.

To generate the model with Python 3.12 or 3.13, use an isolated
environment with `ultralytics==8.4.174`, `coremltools==9.0`, and
`numpy<=2.3.5`. In a scratch directory, run:

```sh
yolo export model=yolo26l-objv1-150.pt format=coreml imgsz=640 quantize=16 device=cpu
```

Copy the resulting package to `Seer/Objects365.mlpackage` and the matching
`models/objects365.names` from the project root to `Seer/objects365.names`.
