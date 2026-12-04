(function () {
  "use strict";

  const home = { yaw: 0.58, pitch: 0.42, zoom: 1 };
  const anchors = [
    { point: [-1.3, 4.35, -4.21], axis: 2, side: -1 },
    { point: [2.25, 2.4, -4.21], axis: 2, side: -1 },
    { point: [5.2, 4.6, -4.21], axis: 2, side: -1 },
    { point: [-6.65, 3.55, -0.22], axis: 0, side: -1 },
  ];
  const faceAxes = [[2, 1], [0, 2], [0, 1]];
  const materials = {
    ground: { color: [39, 89, 102], density: 52, shade: 0.16 },
    concrete: { color: [73, 171, 196], density: 125, shade: 0.28 },
    edge: { color: [95, 193, 217], density: 150, shade: 0.3 },
    roof: { color: [54, 131, 158], density: 112, shade: 0.24 },
    glass: { color: [35, 112, 142], density: 48, shade: 0.14 },
    dark: { color: [22, 66, 94], density: 48, shade: 0.15 },
    scatter: { color: [60, 126, 144], density: 115, pointOnly: true },
  };

  function buildSurfaces() {
    const surfaces = [];
    let seed = 23819;
    let order = 0;

    function random() {
      seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
      return seed / 4294967296;
    }

    function panel(axis, side, plane, minU, minV, maxU, maxV, material) {
      const [uAxis, vAxis] = faceAxes[axis];
      const width = maxU - minU;
      const height = maxV - minV;

      function point(u, v, offset = 0) {
        const vertex = [0, 0, 0];
        vertex[axis] = plane + offset;
        vertex[uAxis] = u;
        vertex[vAxis] = v;
        return vertex;
      }

      const points = Array.from({ length: 5 }, () => []);
      const count = Math.ceil(width * height * material.density);
      const mottling = random() * 12;
      for (let index = 0; index < count; index += 1) {
        const u = minU + random() * width;
        const v = minV + random() * height;
        const texture = Math.sin(u * 3.1 + v * 1.7 + mottling);
        const luminance = random() + texture * 0.14;
        if (luminance < 0.1) continue;

        const tone = Math.min(4, Math.floor(luminance * 4.1));
        const jitter = (random() - 0.5) * (axis === 1 ? 0.048 : 0.023);
        points[tone].push(...point(u, v, jitter));
      }

      surfaces.push({
        axis,
        side,
        order,
        material,
        center: point(minU + width / 2, minV + height / 2),
        corners: [
          point(minU, minV),
          point(maxU, minV),
          point(maxU, maxV),
          point(minU, maxV),
        ],
        points: points.map((group) => new Float32Array(group)),
      });
    }

    function box(x, y, z, width, height, depth, wall, top = wall) {
      panel(2, -1, z, x, y, x + width, y + height, wall);
      panel(2, 1, z + depth, x, y, x + width, y + height, wall);
      panel(0, -1, x, z, y, z + depth, y + height, wall);
      panel(0, 1, x + width, z, y, z + depth, y + height, wall);
      panel(1, 1, y + height, x, z, x + width, z + depth, top);
    }

    function facade(axis, side, plane, start, end, bays) {
      const bay = (end - start) / bays;
      const recessed = plane - side * 0.095;
      const trimPlane = plane + side * 0.014;
      panel(axis, side, plane, start, 0.16, end, 0.49, materials.concrete);

      for (let floor = 0; floor < 5; floor += 1) {
        const sill = 0.49 + floor * 1.08;
        const top = sill + 1.08;
        panel(axis, side, plane, start, sill, end, sill + 0.24, materials.concrete);
        panel(axis, side, trimPlane, start, top - 0.12, end, top, materials.edge);

        for (let index = 0; index < bays; index += 1) {
          const left = start + index * bay;
          const right = left + bay;
          const columnWidth = index % 3 === 0 ? 0.21 : 0.14;
          const windowLeft = left + columnWidth;
          const windowRight = right - 0.11;
          const windowBottom = sill + 0.24;
          const windowTop = top - 0.12;
          const divider = (windowLeft + windowRight) / 2;

          panel(axis, side, plane, left, windowBottom, windowLeft, windowTop, materials.concrete);
          panel(axis, side, plane, windowRight, windowBottom, right, windowTop, materials.concrete);
          panel(axis, side, recessed, windowLeft, windowBottom, windowRight, windowTop, materials.glass);
          panel(axis, side, trimPlane, windowLeft, windowBottom, windowRight, windowBottom + 0.034, materials.edge);
          panel(axis, side, trimPlane, divider - 0.026, windowBottom, divider + 0.026, windowTop, materials.roof);
        }
      }

      panel(axis, side, plane, start, 5.89, end, 6.13, materials.concrete);
    }

    box(-8.05, -0.14, -5.13, 16.3, 0.14, 10.18, materials.dark, materials.ground);
    box(-7.08, 0.002, -4.78, 14.16, 0.13, 9.32, materials.roof, materials.concrete);
    box(-8.15, 0.002, -4.15, 0.55, 0.13, 7.7, materials.roof, materials.ground);

    order = 1;
    facade(2, -1, -4.1, -6.58, 6.58, 11);
    facade(2, 1, 3.95, -6.58, 6.58, 10);
    facade(0, -1, -6.58, -4.1, 3.95, 6);
    facade(0, 1, 6.58, -4.1, 3.95, 6);

    panel(1, 1, 5.98, -6.58, -4.1, 6.58, 3.95, materials.roof);
    order = 2;
    const roofY = 5.98;
    const parapet = 0.19;
    box(-6.62, roofY, -4.13, 13.24, 0.19, parapet, materials.edge, materials.roof);
    box(-6.62, roofY, 3.85, 13.24, 0.19, parapet, materials.edge, materials.roof);
    box(-6.62, roofY, -3.94, parapet, 0.19, 7.79, materials.edge, materials.roof);
    box(6.43, roofY, -3.94, parapet, 0.19, 7.79, materials.edge, materials.roof);
    box(-4.64, roofY, 0.55, 3.65, 0.64, 2.39, materials.concrete, materials.roof);
    box(-4.76, 6.62, 0.43, 3.89, 0.11, 2.63, materials.edge, materials.roof);
    box(2.23, roofY, 0.91, 3.16, 0.43, 1.8, materials.concrete, materials.roof);
    box(2.14, 6.41, 0.82, 3.34, 0.1, 1.98, materials.edge, materials.roof);
    box(-1.25, roofY, -1.02, 5.63, 0.08, 0.19, materials.roof);
    box(1.13, roofY, -2.39, 0.2, 0.08, 2.26, materials.roof);

    for (let index = 0; index < 11; index += 1) {
      const edge = -1.15 + index * 0.47;
      box(edge, roofY, 3.21, 0.26, 0.14, 0.37, materials.dark, materials.roof);
    }

    order = 1;
    box(-6.7, 0.13, -4.25, 0.29, 5.85, 0.29, materials.edge);
    box(6.4, 0.13, -4.25, 0.29, 5.85, 0.29, materials.edge);
    box(-0.24, 0.13, -4.23, 0.41, 5.85, 0.26, materials.concrete);
    box(-6.69, 0.13, 3.76, 0.29, 5.85, 0.29, materials.edge);
    box(-2.29, 0.13, -4.71, 3.33, 0.12, 0.77, materials.edge, materials.roof);
    box(-2.29, 0.13, -4.89, 3.33, 0.055, 0.3, materials.roof);
    box(3.67, 0.057, -4.92, 3.12, 0.065, 0.21, materials.concrete);
    box(-7.06, 0.065, -2.7, 0.18, 0.14, 4.38, materials.roof);

    // Overshoot around the slab gives the ground its irregular scan perimeter.
    order = 0;
    for (let index = 0; index < 84; index += 1) {
      const x = random() * 18.3 - 9.15;
      const z = index < 51 ? -5.3 - random() * 1.1 : 5.08 + random() * 0.63;
      const spread = 0.08 + random() * 0.3;
      panel(1, 1, -0.13 + random() * 0.028, x, z, x + spread, z + spread, materials.scatter);
    }

    return surfaces;
  }

  function clamp(value, min, max) {
    return Math.max(min, Math.min(max, value));
  }

  function shade(color, amount) {
    return `rgb(${color.map((channel) => Math.min(255, Math.round(channel * amount))).join(",")})`;
  }

  window.createBuildingScan = function createBuildingScan({ canvas, pinLayer, defects, onSelect }) {
    const context = canvas.getContext("2d");
    const surfaces = buildSurfaces();
    const view = { ...home };
    const eventScope = new AbortController();
    const eventOptions = { signal: eventScope.signal };
    const projected = [0, 0, 0];
    let layer = "points";
    let pointer;
    let frameId = 0;
    let showPins = true;

    const pins = defects.slice(0, anchors.length).map((defect, index) => {
      const button = document.createElement("button");
      const dot = document.createElement("span");
      button.type = "button";
      button.className = "scan-pin";
      button.dataset.defectId = defect.id;
      button.dataset.tone = defect.tone ?? (defect.id === "DF-003" ? "rose" : "amber");
      button.setAttribute("aria-label", `${defect.id} ${defect.type}`);
      button.setAttribute("aria-pressed", "false");
      dot.className = "scan-pin-dot";
      dot.textContent = defect.id.slice(-2);
      dot.setAttribute("aria-hidden", "true");
      button.append(dot);
      button.addEventListener("click", () => onSelect(defect.id), eventOptions);
      pinLayer.append(button);
      return { button, anchor: anchors[index] };
    });

    if (!canvas.hasAttribute("tabindex")) canvas.tabIndex = 0;

    function requestRender() {
      if (!frameId) frameId = window.requestAnimationFrame(render);
    }

    function render() {
      frameId = 0;
      const { clientWidth: width, clientHeight: height } = canvas;
      if (!width || !height || !context) return;

      const pixelRatio = Math.min(2, window.devicePixelRatio || 1);
      const pixelWidth = Math.round(width * pixelRatio);
      const pixelHeight = Math.round(height * pixelRatio);
      if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
        canvas.width = pixelWidth;
        canvas.height = pixelHeight;
      }
      context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
      context.clearRect(0, 0, width, height);

      const cosYaw = Math.cos(view.yaw);
      const sinYaw = Math.sin(view.yaw);
      const cosPitch = Math.cos(view.pitch);
      const sinPitch = Math.sin(view.pitch);
      const facing = [-sinYaw * cosPitch, sinPitch, -cosYaw * cosPitch];
      const scale = Math.min(width / 24.8, height / 14.05) * view.zoom;

      function project(x, y, z) {
        const centeredY = y - 2.55;
        const horizontalDepth = sinYaw * x + cosYaw * z;
        const depth = cosPitch * horizontalDepth - sinPitch * centeredY;
        const perspective = scale * 33 / (33 + depth);
        projected[0] = width * 0.51 + (cosYaw * x - sinYaw * z) * perspective;
        projected[1] = height * 0.49 - (cosPitch * centeredY + sinPitch * horizontalDepth) * perspective;
        projected[2] = depth;
        return projected;
      }

      function line(from, to) {
        const [x, y] = project(...from);
        context.moveTo(x, y);
        const [endX, endY] = project(...to);
        context.lineTo(endX, endY);
      }

      context.beginPath();
      context.lineWidth = 0.7;
      context.strokeStyle = "#34546b50";
      for (let offset = -10; offset <= 10; offset += 1) {
        line([offset, -0.19, -9], [offset, -0.19, 9]);
        line([-10, -0.19, offset * 0.9], [10, -0.19, offset * 0.9]);
      }
      context.stroke();

      const visible = [];
      for (const surface of surfaces) {
        const { axis, side, center } = surface;
        if (facing[axis] * side <= 0.015) continue;
        visible.push({ surface, depth: project(...center)[2] });
      }
      visible.sort((first, second) => first.surface.order - second.surface.order || second.depth - first.depth);

      const mesh = layer === "mesh";
      const pointSize = clamp(scale / 43, 0.72, 1.52);
      for (const { surface } of visible) {
        const { axis, side, corners, material, points } = surface;
        const lighting = axis === 1 ? 1.06 : axis === 0 ? 0.85 : side === -1 ? 1 : 0.82;

        if (!material.pointOnly) {
          context.beginPath();
          const [firstX, firstY] = project(...corners[0]);
          context.moveTo(firstX, firstY);
          for (const corner of corners.slice(1)) {
            const [x, y] = project(...corner);
            context.lineTo(x, y);
          }
          context.closePath();
          context.fillStyle = shade(material.color, lighting * (mesh ? material.shade + 0.46 : material.shade));
          context.fill();

          if (mesh) {
            context.strokeStyle = shade(material.color, lighting * 0.79);
            context.lineWidth = 0.55;
            context.stroke();
          }
        }
        if (mesh) continue;

        for (let tone = 0; tone < points.length; tone += 1) {
          const group = points[tone];
          const size = pointSize * (tone === 4 ? 1.4 : 1);
          context.fillStyle = shade(material.color, lighting * (0.54 + tone * 0.2));
          for (let index = 0; index < group.length; index += 3) {
            const [x, y] = project(group[index], group[index + 1], group[index + 2]);
            context.fillRect(x, y, size, size);
          }
        }
      }

      for (const { button, anchor } of pins) {
        const [x, y] = project(...anchor.point);
        button.hidden = !showPins || facing[anchor.axis] * anchor.side <= 0.08 ||
          x < 18 || x > width - 18 || y < 18 || y > height - 18;
        button.style.left = `${x}px`;
        button.style.top = `${y}px`;
      }
    }

    function rotate(dx, dy) {
      view.yaw += dx * 0.009;
      view.pitch = clamp(view.pitch + dy * 0.007, 0.15, 1.2);
      requestRender();
    }

    function zoom(factor) {
      view.zoom = clamp(view.zoom * factor, 0.62, 2.5);
      requestRender();
    }

    function reset() {
      Object.assign(view, home);
      requestRender();
    }

    canvas.addEventListener("pointerdown", (event) => {
      if (event.button !== 0 || !event.isPrimary) return;
      pointer = { id: event.pointerId, x: event.clientX, y: event.clientY };
      canvas.setPointerCapture(event.pointerId);
      canvas.classList.add("is-dragging");
    }, eventOptions);

    canvas.addEventListener("pointermove", (event) => {
      if (pointer?.id !== event.pointerId) return;
      rotate(event.clientX - pointer.x, event.clientY - pointer.y);
      pointer.x = event.clientX;
      pointer.y = event.clientY;
    }, eventOptions);

    canvas.addEventListener("lostpointercapture", () => {
      pointer = undefined;
      canvas.classList.remove("is-dragging");
    }, eventOptions);

    canvas.addEventListener("wheel", (event) => {
      event.preventDefault();
      const delta = event.deltaMode === 1 ? event.deltaY * 15 : event.deltaY;
      zoom(Math.exp(clamp(-delta * 0.0017, -0.34, 0.34)));
    }, { ...eventOptions, passive: false });

    const keyActions = {
      ArrowLeft: () => rotate(-20, 0),
      ArrowRight: () => rotate(20, 0),
      ArrowUp: () => rotate(0, 20),
      ArrowDown: () => rotate(0, -20),
      "+": () => zoom(1.17),
      "=": () => zoom(1.17),
      "-": () => zoom(0.85),
      Home: reset,
    };
    canvas.addEventListener("keydown", (event) => {
      if (!Object.hasOwn(keyActions, event.key)) return;
      event.preventDefault();
      keyActions[event.key]();
    }, eventOptions);

    const resizeObserver = new ResizeObserver(requestRender);
    resizeObserver.observe(canvas);
    requestRender();

    return {
      rotate,
      zoom,
      reset,
      setLayer(next) {
        if (next !== "points" && next !== "mesh") return;
        layer = next;
        requestRender();
      },
      setSelected(id) {
        for (const { button } of pins) {
          const active = button.dataset.defectId === id;
          button.classList.toggle("is-selected", active);
          button.setAttribute("aria-pressed", String(active));
        }
      },
      setRejected(ids) {
        const rejected = new Set(ids);
        for (const { button } of pins) {
          button.classList.toggle("is-rejected", rejected.has(button.dataset.defectId));
        }
      },
      setPinsVisible(visible) {
        showPins = visible;
        requestRender();
      },
      destroy() {
        eventScope.abort();
        resizeObserver.disconnect();
        window.cancelAnimationFrame(frameId);
        canvas.classList.remove("is-dragging");
        for (const { button } of pins) button.remove();
      },
    };
  };
})();
