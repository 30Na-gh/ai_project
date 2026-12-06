/* M11: zero-dependency interactive SVG subgraph viewer (no external library).
   Hand-written force layout + node drag + wheel zoom + background pan. */
(function () {
  "use strict";

  var STATE_VARS = {
    valid: "--status-valid",
    repealed: "--status-repealed",
    amended: "--status-amended",
    superseded: "--status-superseded",
    unknown: "--status-unknown"
  };
  var RELATION_COLORS = {
    repeal: "#c62828",
    amend: "#f9a825",
    supplement: "#2e7d32",
    exception: "#1565c0",
    supersede: "#757575"
  };
  var SVG_NS = "http://www.w3.org/2000/svg";

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || "#757575";
  }

  function el(tag, attrs) {
    var node = document.createElementNS(SVG_NS, tag);
    for (var key in attrs) node.setAttribute(key, attrs[key]);
    return node;
  }

  function layout(nodes, edges, width, height) {
    var n = nodes.length;
    var cx = width / 2, cy = height / 2;
    var radius = Math.min(width, height) / 3;
    nodes.forEach(function (node, i) {
      var angle = (2 * Math.PI * i) / Math.max(1, n);
      node.x = cx + radius * Math.cos(angle);
      node.y = cy + radius * Math.sin(angle);
      node.vx = 0; node.vy = 0;
    });
    var byId = {};
    nodes.forEach(function (node) { byId[node.id] = node; });
    var links = edges
      .map(function (e) { return { a: byId[e.source], b: byId[e.target] }; })
      .filter(function (l) { return l.a && l.b && l.a !== l.b; });
    var ideal = Math.max(90, Math.min(180, 600 / Math.max(1, n)));
    for (var iter = 0; iter < 260; iter++) {
      var i, j, dx, dy, dist, force;
      for (i = 0; i < n; i++) {
        for (j = i + 1; j < n; j++) {
          dx = nodes[i].x - nodes[j].x;
          dy = nodes[i].y - nodes[j].y;
          dist = Math.sqrt(dx * dx + dy * dy) || 0.01;
          force = 9000 / (dist * dist);
          dx /= dist; dy /= dist;
          nodes[i].vx += dx * force; nodes[i].vy += dy * force;
          nodes[j].vx -= dx * force; nodes[j].vy -= dy * force;
        }
      }
      links.forEach(function (l) {
        dx = l.b.x - l.a.x; dy = l.b.y - l.a.y;
        dist = Math.sqrt(dx * dx + dy * dy) || 0.01;
        force = (dist - ideal) * 0.02;
        dx /= dist; dy /= dist;
        l.a.vx += dx * force; l.a.vy += dy * force;
        l.b.vx -= dx * force; l.b.vy -= dy * force;
      });
      nodes.forEach(function (node) {
        node.vx += (cx - node.x) * 0.004;
        node.vy += (cy - node.y) * 0.004;
        node.x += Math.max(-12, Math.min(12, node.vx));
        node.y += Math.max(-12, Math.min(12, node.vy));
        node.vx *= 0.6; node.vy *= 0.6;
        node.x = Math.max(40, Math.min(width - 40, node.x));
        node.y = Math.max(40, Math.min(height - 40, node.y));
      });
    }
  }

  function render(svg, data) {
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    var width = svg.clientWidth || 860;
    var height = svg.clientHeight || 460;
    svg.setAttribute("viewBox", "0 0 " + width + " " + height);

    var nodes = (data.nodes || []).map(function (n) {
      return { id: n.id, title: n.title, number: n.number, type: n.clause_type,
               date: n.date, state: n.state, stateLabel: n.state_label_fa, x: 0, y: 0, vx: 0, vy: 0 };
    });
    var edges = data.edges || [];
    layout(nodes, edges, width, height);

    var defs = el("defs", {});
    Object.keys(RELATION_COLORS).forEach(function (rel) {
      var marker = el("marker", { id: "arrow-" + rel, viewBox: "0 0 10 10",
        refX: 24, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" });
      marker.appendChild(el("path", { d: "M 0 0 L 10 5 L 0 10 z", fill: RELATION_COLORS[rel] }));
      defs.appendChild(marker);
    });
    svg.appendChild(defs);

    var world = el("g", {});
    svg.appendChild(world);
    var edgeLayer = el("g", {});
    var nodeLayer = el("g", {});
    world.appendChild(edgeLayer);
    world.appendChild(nodeLayer);

    var byId = {};
    nodes.forEach(function (node) { byId[node.id] = node; });
    var edgeEls = edges.map(function (e) {
      var group = el("g", { "class": "graph-edge" });
      var color = RELATION_COLORS[e.relation_type] || "#757575";
      var line = el("line", { stroke: color, "marker-end": "url(#arrow-" + e.relation_type + ")" });
      var label = el("text", { "text-anchor": "middle" });
      label.textContent = e.relation_label_fa || e.relation_type;
      var tip = el("title", {});
      tip.textContent = (e.relation_label_fa || e.relation_type) + " — " + (e.effective_date || e.date);
      group.appendChild(tip);
      group.appendChild(line);
      group.appendChild(label);
      edgeLayer.appendChild(group);
      return { e: e, line: line, label: label };
    });

    var nodeEls = nodes.map(function (node) {
      var group = el("g", { "class": "graph-node" });
      var circle = el("circle", { r: 16, fill: cssVar(STATE_VARS[node.state] || "--status-unknown") });
      var text = el("text", { "text-anchor": "middle", dy: 30 });
      text.textContent = (node.type || "") + " " + (node.number || "");
      var tip = el("title", {});
      tip.textContent = node.title + "\n" + node.id + " — " + node.stateLabel + " (" + node.date + ")";
      group.appendChild(tip);
      group.appendChild(circle);
      group.appendChild(text);
      nodeLayer.appendChild(group);
      node.group = group;
      return node;
    });

    function redraw() {
      nodeEls.forEach(function (node) {
        node.group.setAttribute("transform", "translate(" + node.x + "," + node.y + ")");
      });
      edgeEls.forEach(function (item) {
        var a = byId[item.e.source], b = byId[item.e.target];
        if (!a || !b) return;
        item.line.setAttribute("x1", a.x); item.line.setAttribute("y1", a.y);
        item.line.setAttribute("x2", b.x); item.line.setAttribute("y2", b.y);
        item.label.setAttribute("x", (a.x + b.x) / 2);
        item.label.setAttribute("y", (a.y + b.y) / 2 - 5);
      });
    }
    redraw();

    /* -- interaction: node drag, background pan, wheel zoom -- */
    var view = { x: 0, y: 0, scale: 1 };
    function applyView() {
      world.setAttribute("transform",
        "translate(" + view.x + "," + view.y + ") scale(" + view.scale + ")");
    }
    function svgPoint(evt) {
      var rect = svg.getBoundingClientRect();
      return {
        x: (evt.clientX - rect.left - view.x) / view.scale,
        y: (evt.clientY - rect.top - view.y) / view.scale
      };
    }
    var dragNode = null, panning = false, last = null;
    svg.addEventListener("pointerdown", function (evt) {
      var target = evt.target.closest ? evt.target.closest(".graph-node") : null;
      if (target) {
        dragNode = nodeEls.find(function (n) { return n.group === target; }) || null;
      } else {
        panning = true;
      }
      last = { x: evt.clientX, y: evt.clientY };
      svg.setPointerCapture(evt.pointerId);
      evt.preventDefault();
    });
    svg.addEventListener("pointermove", function (evt) {
      if (!last) return;
      var dx = evt.clientX - last.x, dy = evt.clientY - last.y;
      last = { x: evt.clientX, y: evt.clientY };
      if (dragNode) {
        dragNode.x += dx / view.scale;
        dragNode.y += dy / view.scale;
        redraw();
      } else if (panning) {
        view.x += dx; view.y += dy;
        applyView();
      }
    });
    function endDrag() { dragNode = null; panning = false; last = null; }
    svg.addEventListener("pointerup", endDrag);
    svg.addEventListener("pointercancel", endDrag);
    svg.addEventListener("wheel", function (evt) {
      evt.preventDefault();
      var rect = svg.getBoundingClientRect();
      var mx = evt.clientX - rect.left, my = evt.clientY - rect.top;
      var factor = evt.deltaY < 0 ? 1.15 : 1 / 1.15;
      var next = Math.max(0.3, Math.min(4, view.scale * factor));
      view.x = mx - (mx - view.x) * (next / view.scale);
      view.y = my - (my - view.y) * (next / view.scale);
      view.scale = next;
      applyView();
    }, { passive: false });
  }

  window.GraphViewer = { render: render, RELATION_COLORS: RELATION_COLORS };
})();