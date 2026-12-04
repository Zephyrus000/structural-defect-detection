# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Prototype decision: standalone HTML, CSS and JavaScript, with an IndexedDB review store. The brief leaves the production stack open.

## Users

Construction inspection staff and administrators monitoring structural defects captured by a drone.

## Product purpose

Read the model’s current prediction beside its camera location, find previous detections by ID and inspect the captured evidence at its location on a building scan. Reviewers can flag a detection as rejected for continuous learning.

## Capabilities and constraints

- The camera view shows frame rate, latency, bounding boxes and segmentation. History exposes detection ID, type and model confidence.
- The building view supports interactive 3D navigation. A defect pin opens its detection and segmentation evidence in a right-side review panel.
- Reject attaches a review label to the stored record. It preserves the original detection and capture.
- The supplied Figma frames define the screen hierarchy. Two supplied construction scans provide references for the 3D presentation.
- The prototype uses a representative camera image, an illustrative scan model and sample telemetry. The production stream, database service and training pipeline remain open integration decisions.
