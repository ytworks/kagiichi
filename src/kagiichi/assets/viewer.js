(() => {
  "use strict";
  const el = id => document.getElementById(id);
  const {pdb, sites} = JSON.parse(el("results").textContent);
  const colors = new Map([
    ["Donor", "#4285ff"], ["Acceptor", "#ff525c"], ["Aromatic", "#bd82ff"],
    ["Hydrophobe", "#ffda40"], ["LumpedHydrophobe", "#ffda40"],
    ["PosIonizable", "#47defc"], ["NegIonizable", "#ff903a"], ["ZnBinder", "#60df75"]
  ]);
  const color = type => colors.get(type) ?? "#cccccc";
  const number = value => value.toLocaleString("en-US");
  const pad = rank => String(rank).padStart(2, "0");
  const xyz = ([x, y, z]) => ({x, y, z});
  const residue = r => (r.chain.trim() ? r.chain.trim() + ":" : "") +
    r.residue + r.number + r.insertion.trim();
  const atomKey = atom => residue({
    chain: atom.chain, residue: atom.resn, number: atom.resi, insertion: atom.icode
  });
  function element(tag, text) {
    const node = document.createElement(tag);
    node.textContent = text;
    return node;
  }
  function status(message) {
    el("status").textContent = message;
    el("status").hidden = !message;
  }

  let viewer, protein, site, surface, style = "cartoon";
  let models = [], highlighted = null;
  const filtered = new Set();
  const boxColor = "#65e6c3";
  const rankButtons = new Map();

  function corners() {
    return Array.from({length: 8}, (_, mask) => xyz(site.center.map((value, axis) =>
      value + (mask & (1 << axis) ? 0.5 : -0.5) * site.size[axis])));
  }
  function fit(whole = false) {
    if (!viewer) return;
    if (whole || !site) {
      viewer.zoomTo();
    } else {
      // 3Dmol zoomTo selects atoms. Use the box extents even in a sparse pocket.
      const bounds = viewer.addModel();
      bounds.addAtoms(corners().map(vertex => ({...vertex, elem: "C"})));
      viewer.zoomTo({model: bounds.getID()});
      viewer.removeModel(bounds);
    }
    const scene = el("scene");
    viewer.zoom(0.9 * Math.min(1, scene.clientWidth / scene.clientHeight));
  }
  function showFeature(feature) {
    el("point-name").textContent = feature.type + "  ·  " + feature.id;
    el("point-name").style.color = color(feature.type);
    el("point-geometry").textContent = feature.center.map(n => n.toFixed(2)).join(", ") +
      " Å  ·  r " + feature.radius.toFixed(2) + " Å";
    el("point-support").textContent = number(feature.fragments) + " fragments  ·  " +
      number(feature.scaffolds) + " scaffolds";
    el("point-residues").textContent = feature.residues;
    el("point").hidden = false;
  }
  function shapes() {
    el("point").hidden = true;
    el("legend").hidden = !el("features").checked;
    if (!viewer || !site) return;
    viewer.removeAllShapes();
    if (el("box").checked) {
      const points = corners();
      // Each pair differing by one bit corresponds to one axis-aligned edge.
      points.forEach((start, index) => {
        for (const bit of [1, 2, 4]) {
          if (index & bit) continue;
          viewer.addCylinder({start, end: points[index | bit], color: boxColor, radius: 0.07});
        }
      });
    }
    if (el("features").checked) {
      for (const feature of site.features) {
        if (filtered.has(feature.type)) continue;
        const center = xyz(feature.center);
        const tint = color(feature.type);
        // 3Dmol 2.5.5 depth-tests translucent objects against one another. An opaque
        // marker keeps the centroid visible through a surface; the shell shows the RMS radius.
        viewer.addSphere({center, radius: feature.radius * 0.55, color: tint});
        viewer.addSphere({center, radius: feature.radius, color: tint, opacity: 0.48,
          clickable: true, callback: () => showFeature(feature)});
      }
    }
    viewer.render();
  }
  function legend() {
    filtered.clear();
    el("legend").replaceChildren();
    const counts = new Map();
    for (const {type} of site.features) counts.set(type, (counts.get(type) ?? 0) + 1);
    for (const [type, count] of counts) {
      const button = element("button", type + " · " + count);
      const dot = element("i", "");
      dot.style.backgroundColor = color(type);
      button.prepend(dot);
      button.title = "Toggle this type. A dot marks the center and a shell shows the radius. Click for details.";
      button.setAttribute("aria-pressed", "true");
      button.onclick = () => {
        if (!filtered.delete(type)) filtered.add(type);
        button.setAttribute("aria-pressed", !filtered.has(type));
        shapes();
      };
      el("legend").append(button);
    }
  }
  function drawProtein() {
    if (!viewer) return;
    viewer.removeAllLabels();
    const styles = {
      cartoon: {cartoon: {color: "#a2c3df", opacity: site ? 0.64 : 1}},
      stick: {stick: {radius: 0.1, colorscheme: "whiteCarbon"}},
      surface: {}
    };
    protein.setStyle({}, styles[style]);
    if (site) {
      const names = new Set(site.residues.map(residue));
      const nearby = protein.selectedAtoms({predicate: atom => names.has(atomKey(atom))});
      if (el("contacts").checked && nearby.length) {
        viewer.addStyle({model: protein.getID(), index: nearby.map(a => a.index)}, {
          stick: {radius: 0.18, colorscheme: "whiteCarbon"}
        });
      }
      if (el("labels").checked || highlighted) {
        for (const atom of nearby) {
          if (atom.atom !== "CA") continue;
          const name = atomKey(atom);
          if (highlighted && name !== highlighted) continue;
          viewer.addLabel(name, {
            position: xyz([atom.x, atom.y, atom.z]), fontSize: 12, fontColor: "white",
            backgroundColor: "#102438", backgroundOpacity: 0.83, borderThickness: 0
          }, undefined, true);
        }
      }
    }
    viewer.render();
  }
  async function representation(next) {
    if (!viewer || next === style) return;
    style = next;
    const controls = el("style").querySelectorAll("button");
    controls.forEach(b => b.setAttribute("aria-pressed", b.dataset.style === style));
    status("");
    if (surface !== undefined) {
      viewer.removeSurface(surface);
      surface = undefined;
    }
    drawProtein();
    if (style === "surface") {
      status("Calculating surface…");
      controls.forEach(b => b.disabled = true);
      try {
        surface = await viewer.addSurface("VDW", {color: "#a2c3df", opacity: 0.4}, {model: protein.getID()});
        status("");
      } catch {
        representation("cartoon");
        status("Surface unavailable. Showing cartoon.");
      } finally {
        controls.forEach(b => b.disabled = false);
      }
    }
  }
  function poses() {
    el("pose-list").hidden = !el("poses").checked;
    if (!viewer) return;
    models.forEach(model => viewer.removeModel(model));
    models = [];
    if (el("poses").checked) {
      el("pose-list").querySelectorAll("input").forEach((input, index) => {
        if (!input.checked) return;
        const model = viewer.addModel(site.poses[index].mol, "sdf", {keepH: false});
        model.setStyle({}, {stick: {radius: 0.17, colorscheme: "greenCarbon"}});
        models.push(model);
      });
    }
    viewer.render();
  }
  function siteControls() {
    el("selection").replaceChildren(
      element("strong", "Site " + pad(site.rank)),
      element("span", number(site.scaffolds) + " scaffolds · " + site.features.length + " features")
    );
    rankButtons.forEach((button, row) => button.setAttribute("aria-pressed", row === site));
    el("pose-count").textContent = site.poses.length;
    el("poses").disabled = !site.poses.length;
    el("pose-list").replaceChildren();
    for (const pose of site.poses) {
      const label = element("label", pose.id);
      const input = document.createElement("input");
      input.type = "checkbox";
      input.checked = true;
      input.onchange = poses;
      label.prepend(input);
      el("pose-list").append(label);
    }
    el("residue-count").textContent = site.residues.length;
    el("residue-list").replaceChildren();
    highlighted = null;
    for (const row of site.residues) {
      const name = residue(row);
      const button = element("button", name);
      button.title = "Label this residue · " + row.n_fragments + " fragments";
      button.setAttribute("aria-pressed", "false");
      button.onclick = () => {
        highlighted = highlighted === name ? null : name;
        for (const b of el("residue-list").children) {
          b.setAttribute("aria-pressed", b.textContent === highlighted);
        }
        drawProtein();
      };
      el("residue-list").append(button);
    }
  }
  function boxControls() {
    el("coordinates").replaceChildren();
    for (const [name, values] of [["Center", site.center], ["Size", site.size]]) {
      const row = document.createElement("tr");
      row.append(element("th", name), ...values.map(value => element("td", value.toFixed(3))));
      el("coordinates").append(row);
    }
    const link = el("download");
    if (link.href) URL.revokeObjectURL(link.href);
    link.href = URL.createObjectURL(new Blob([site.box], {type: "text/csv"}));
    link.download = "site-" + pad(site.rank) + "-box.csv";
    el("copy-manually").hidden = true;
    el("copy").textContent = "Copy values";
  }
  function select(row) {
    site = row;
    siteControls();
    boxControls();
    legend();
    poses();
    drawProtein();
    shapes();
    fit();
  }
  function ranking() {
    el("site-count").textContent = sites.length;
    if (!sites.length) {
      document.querySelectorAll(".site-only").forEach(node => node.hidden = true);
      el("empty").hidden = false;
      drawProtein();
      fit();
      return;
    }
    const head = document.createElement("div");
    head.className = "rank";
    for (const text of ["Rank", "Score", "Fragments", "Stability"]) head.append(element("span", text));
    el("ranking").append(head);
    for (const row of sites) {
      const button = document.createElement("button");
      button.className = "rank";
      button.append(
        element("strong", pad(row.rank)), element("span", row.score.toPrecision(3)),
        element("span", number(row.fragments)), element("span", Math.round(row.stability * 100) + "%")
      );
      button.onclick = () => select(row);
      el("ranking").append(button);
      rankButtons.set(row, button);
    }
    select(sites[0]);
  }

  el("copy").onclick = async () => {
    const row = site;
    const values = row.box.trim().split(/\r?\n/)[1];
    try {
      await navigator.clipboard.writeText(values);
      if (site === row) el("copy").textContent = "Copied";
    } catch {
      if (site !== row) return;
      const input = el("copy-manually");
      input.value = values;
      input.hidden = false;
      input.select();
    }
  };
  el("close").onclick = () => el("point").hidden = true;
  el("whole").onclick = () => fit(true);
  el("focus").onclick = () => fit();
  el("reset").onclick = () => {
    if (!viewer) return;
    viewer.setView([0, 0, 0, 0, 0, 0, 0, 1]);
    fit();
  };
  el("box").onchange = el("features").onchange = shapes;
  el("contacts").onchange = el("labels").onchange = drawProtein;
  el("poses").onchange = poses;
  for (const b of el("style").children) b.onclick = () => representation(b.dataset.style);
  try {
    viewer = $3Dmol.createViewer(el("scene"), {backgroundColor: "#101e2e", antialias: true});
    protein = viewer.addModel(pdb, "pdb");
    const atoms = protein.selectedAtoms({});
    const residues = new Set(atoms.map(atomKey));
    el("protein-summary").textContent = number(residues.size) + " residues  ·  " + number(atoms.length) + " atoms";
    new ResizeObserver(() => viewer.resize()).observe(el("scene"));
  } catch (error) {
    console.error(error);
    viewer = null;
    status("3D view unavailable. Open this file in a WebGL-enabled browser.");
  }
  ranking();
})();
