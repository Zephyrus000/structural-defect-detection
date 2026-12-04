---
name: AeroInspect
description: A field console for drone-based structural inspection.
colors:
  ground: "#10141d"
  header: "#111620"
  surface: "#171d29"
  surface-raised: "#1e2737"
  surface-active: "#1b2c47"
  border: "#2c374a"
  border-soft: "#253042"
  text: "#eef2fa"
  secondary: "#b6c2d5"
  muted: "#93a3bb"
  blue: "#8db7ff"
  blue-fill: "#93bcff"
  green: "#62d9aa"
  amber: "#ffca76"
  rose: "#ff9cae"
  review-action: "#203352"
  review-action-text: "#c0d8ff"
  reject-surface: "#32232e"
  prediction-surface: "#131c2b"
typography:
  headline:
    fontFamily: "Segoe UI, system-ui, sans-serif"
    fontSize: "2rem"
    fontWeight: 700
    lineHeight: 1.15
    letterSpacing: "-.035em"
  defect-title:
    fontFamily: "Segoe UI, system-ui, sans-serif"
    fontSize: "1.32rem"
    fontWeight: 675
    lineHeight: 1.25
    letterSpacing: "-.025em"
  panel-title:
    fontFamily: "Segoe UI, system-ui, sans-serif"
    fontSize: ".98rem"
    fontWeight: 650
    lineHeight: 1.3
  record-id:
    fontFamily: "ui-monospace, Cascadia Mono, Consolas, monospace"
    fontSize: ".76rem"
    fontWeight: 650
  action:
    fontFamily: "Segoe UI, system-ui, sans-serif"
    fontSize: ".82rem"
    fontWeight: 650
    lineHeight: 1.2
rounded:
  chip: "5px"
  control: "7px"
  grouped-control: "8px"
  prediction: "9px"
  panel: "12px"
spacing:
  panel-inset: "16px"
  workspace-gap: "18px"
  desktop-gutter: "36px"
  mobile-gutter: "14px"
components:
  panel:
    backgroundColor: "{colors.surface}"
    rounded: "{rounded.panel}"
  prediction-card:
    backgroundColor: "{colors.prediction-surface}"
    rounded: "{rounded.prediction}"
    padding: "13px 13px 14px"
  button-review:
    backgroundColor: "{colors.review-action}"
    textColor: "{colors.review-action-text}"
    typography: "{typography.action}"
    rounded: "{rounded.control}"
    padding: "8px 11px"
  button-reject:
    backgroundColor: "{colors.reject-surface}"
    textColor: "{colors.rose}"
    typography: "{typography.action}"
    rounded: "{rounded.control}"
    padding: "8px 11px"
  icon-button:
    textColor: "{colors.secondary}"
    rounded: "{rounded.control}"
    size: "44px"
  navigation-link:
    textColor: "{colors.secondary}"
    rounded: "{rounded.grouped-control}"
    padding: "0 15px"
  annotation-toggle:
    textColor: "{colors.secondary}"
    rounded: "{rounded.chip}"
    padding: "4px 9px"
---

# Design System: AeroInspect

## Overview

**Creative North Star: "Annotated Survey Sheet"**

AeroInspect is an operational console. A large camera or scan stage carries the evidence. An adjacent rail holds the prediction, history or review for the same inspection. Compact controls and lined panels support quick comparison during an inspection.

The camera shows an ImageGen photograph of a weathered concrete structure, stored as `assets/drone-feed.webp`. Review crops reuse its source coordinates. The teal point cloud and mesh are generated from the same procedural building geometry, with pins anchored to the model.

## Colors

Slate blue marks the active view, selected layers, focus and confidence. Graphite surfaces and one-pixel borders define the workspace. Bright text carries labels and values, while secondary and muted text carry supporting data.

Amber marks most findings, rose identifies the concrete spalling annotation and the reject action, and green identifies the running feed. Pin numbers, labels and selection outlines carry state alongside color.

## Typography

Use Segoe UI with system fallbacks for headings, navigation and labels. Set detection IDs, in-frame telemetry and model-confidence values in the monospaced stack. Keep IDs and numeric readings compact. Use a 26px screen heading at the mobile breakpoint.

## Layout

The workspace is centered at up to 1512px with 36px desktop gutters. The stage grows to fill the left column beside a 315–348px rail. At 1024px, gutters and the rail tighten. At 850px, the stage and rail stack. At 560px, navigation takes its own full-width row and four telemetry items form a two-by-two grid.

## Elevation & Depth

Panel boundaries use a thin outline and tonal separation. Camera metadata sits on dark translucent plates, with a subtle gradient at the image edges. The scan uses a radial stage background, a perspective grid and soft shadows beneath pins. Expanded camera mode dims the surrounding workspace.

## Shapes

Use 12px panel corners, 7–8px corners for controls and compact corners for tags. Keep detection boxes square with emphasized corners. Draw numbered scan pins as circles inside a 44px target.

## Components

- **Navigation** uses two standard links with an icon and label. The current view has a slate-blue fill and border.
- **Camera overlays** pair compact bounding-box labels with independently switchable segmentation. Use a narrow contour and translucent fill or halo so surface texture remains legible.
- **Prediction and history** pair an emphasized detection title with a labelled confidence meter. History rows stay aligned under ID, type and confidence. Linked IDs open the same record in building analysis.
- **Scan controls** place Point cloud and Mesh above the viewport, rotation and zoom in the stage, and zoom and reset buttons at its edge. A defect index provides the same selections as the pins.
- **Defect review** shows the ID, status and a 4:3 evidence crop with a switchable overlay. Reject uses a rose action with text. The rejected state remains visible on the panel and the pin after the review flag is saved.
- **Interaction** uses a 2px blue focus ring and 160ms color transitions. Reduced-motion preferences remove those transitions.
