#!/usr/bin/env python3
"""Build the in-conversation 250-case interactive SoRoSim preview."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ARRAYS = ROOT / "results/no_load_250/state_estimation/state_estimation_arrays.npz"
OUTPUT = ROOT / "results/no_load_250/state_estimation/interactive_preview.html"


def rounded(values: np.ndarray) -> list:
    return np.round(np.asarray(values, dtype=np.float64), 3).tolist()


def main() -> None:
    arrays = np.load(ARRAYS)
    truth = arrays["truth_cm"] * 10.0
    transformer = arrays["n0_transformer_estimated_cm"] * 10.0
    mlp = arrays["n0_mlp_estimated_cm"] * 10.0
    physics = arrays["n0_physics_estimated_cm"] * 10.0
    pulls_mm = arrays["pulls_m"].reshape(-1) * 1000.0

    payload = {
        "pulls": rounded(pulls_mm),
        "truth": rounded(truth),
        "transformer": rounded(transformer),
        "mlp": rounded(mlp),
        "physics": rounded(physics),
    }
    data_json = json.dumps(payload, separators=(",", ":"))

    fragment = f'''<div id="sorosim-no-load-preview">
  <style>
    #sorosim-no-load-preview {{ color: var(--foreground); font-family: ui-sans-serif, system-ui, sans-serif; width: 100%; box-sizing: border-box; overflow: hidden; }}
    #sorosim-no-load-preview .viz-title {{ font-size: 16px; font-weight: 650; margin: 0 0 8px; }}
    #sorosim-no-load-preview .viz-controls {{ display: grid; grid-template-columns: minmax(180px, 1fr) auto; gap: 12px; align-items: center; margin-bottom: 5px; }}
    #sorosim-no-load-preview input[type="range"] {{ width: 100%; accent-color: var(--viz-series-1); }}
    #sorosim-no-load-preview .case-label {{ min-width: 76px; text-align: right; font-variant-numeric: tabular-nums; font-size: 13px; }}
    #sorosim-no-load-preview .viz-legend {{ display: flex; flex-wrap: wrap; gap: 6px 18px; margin: 2px 0 3px; }}
    #sorosim-no-load-preview .viz-legend button {{ appearance: none; background: transparent; border: 0; color: var(--foreground); padding: 3px 0; font: inherit; font-size: 12px; cursor: pointer; opacity: 1; }}
    #sorosim-no-load-preview .viz-legend button[aria-pressed="false"] {{ opacity: 0.42; text-decoration: line-through; }}
    #sorosim-no-load-preview .swatch {{ display: inline-block; width: 18px; height: 3px; margin-right: 6px; vertical-align: middle; background: var(--series-color); }}
    #sorosim-no-load-preview .viz-detail {{ min-height: 18px; margin: 2px 0 1px; font-size: 12px; color: var(--foreground); font-variant-numeric: tabular-nums; }}
    #sorosim-no-load-preview .viz-plot {{ width: 100%; height: min(68vh, 610px); min-height: 430px; border: 1px solid var(--border); box-sizing: border-box; }}
    @media (max-width: 520px) {{
      #sorosim-no-load-preview .viz-plot {{ height: 470px; min-height: 420px; }}
      #sorosim-no-load-preview .viz-controls {{ grid-template-columns: 1fr auto; }}
    }}
  </style>
  <div class="viz-title">250-case unloaded SoRoSim shapes — N0 exact terminal pose</div>
  <div class="viz-controls">
    <input id="sorosim-case-slider" type="range" min="1" max="250" step="1" value="204" aria-label="Select test case">
    <output id="sorosim-case-label" class="case-label">Case 204</output>
  </div>
  <div class="viz-legend" aria-label="Visible shape estimates">
    <button type="button" data-series="truth" aria-pressed="true"><span class="swatch"></span>Ground Truth</button>
    <button type="button" data-series="transformer" aria-pressed="true"><span class="swatch"></span>1003</button>
    <button type="button" data-series="mlp" aria-pressed="true"><span class="swatch"></span>MLP</button>
    <button type="button" data-series="physics" aria-pressed="true"><span class="swatch"></span>Physics</button>
  </div>
  <div id="sorosim-case-detail" class="viz-detail"></div>
  <div id="sorosim-shape-plot" class="viz-plot" role="img" aria-label="Interactive 3D comparison of SoRoSim truth and three state estimates"></div>
  <script src="https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js"></script>
  <script>
    (() => {{
      const root = document.getElementById('sorosim-no-load-preview');
      const slider = root.querySelector('#sorosim-case-slider');
      const label = root.querySelector('#sorosim-case-label');
      const detail = root.querySelector('#sorosim-case-detail');
      const plot = root.querySelector('#sorosim-shape-plot');
      const data = {data_json};
      const names = {{truth:'Ground Truth', transformer:'1003', mlp:'MLP', physics:'Physics'}};
      const style = getComputedStyle(root);
      const colors = {{
        truth: style.getPropertyValue('--foreground').trim(),
        transformer: style.getPropertyValue('--viz-series-1').trim(),
        mlp: style.getPropertyValue('--viz-series-2').trim(),
        physics: style.getPropertyValue('--viz-series-3').trim()
      }};
      const visible = {{truth:true, transformer:true, mlp:true, physics:true}};
      root.querySelectorAll('.viz-legend button').forEach((button) => {{
        button.style.setProperty('--series-color', colors[button.dataset.series]);
      }});

      const withBase = (shape) => [[0,0,0], ...shape];
      const errorMean = (shape, truthShape) => shape.reduce((sum, point, i) => {{
        const target = truthShape[i];
        return sum + Math.hypot(point[0]-target[0], point[1]-target[1], point[2]-target[2]);
      }}, 0) / shape.length;

      function render() {{
        const index = Number(slider.value) - 1;
        label.value = `Case ${{index + 1}}`;
        label.textContent = `Case ${{index + 1}}`;
        const truthShape = data.truth[index];
        const traces = Object.keys(names).map((key) => {{
          const points = withBase(data[key][index]);
          return {{
            type: 'scatter3d', mode: 'lines+markers', name: names[key],
            x: points.map(p => p[0]), y: points.map(p => p[1]), z: points.map(p => p[2]),
            visible: visible[key] ? true : 'legendonly',
            line: {{color: colors[key], width: key === 'truth' ? 7 : 5}},
            marker: {{color: colors[key], size: key === 'truth' ? 4.8 : 4}},
            hovertemplate: `${{names[key]}}<br>Disk %{{pointNumber}}<br>X=%{{x:.1f}} mm<br>Y=%{{y:.1f}} mm<br>Z=%{{z:.1f}} mm<extra></extra>`
          }};
        }});
        const all = traces.flatMap(t => t.x.map((x,i) => [x,t.y[i],t.z[i]]));
        const bounds = [0,1,2].map(axis => {{
          const values = all.map(p => p[axis]);
          const lo = Math.min(...values), hi = Math.max(...values);
          const pad = Math.max((hi-lo)*0.08, 5);
          return [lo-pad, hi+pad];
        }});
        const foreground = style.getPropertyValue('--foreground').trim();
        const border = style.getPropertyValue('--border').trim();
        const transparent = 'rgba(0,0,0,0)';
        const axisBase = {{titlefont:{{color:foreground,size:12}}, tickfont:{{color:foreground,size:10}}, gridcolor:border, zerolinecolor:border, backgroundcolor:transparent, showbackground:false}};
        const layout = {{
          margin: {{l:0,r:0,t:4,b:0}}, paper_bgcolor: transparent, plot_bgcolor: transparent,
          showlegend: false,
          scene: {{
            xaxis: {{...axisBase, title:'X (mm)', range:bounds[0]}},
            yaxis: {{...axisBase, title:'Y (mm)', range:bounds[1]}},
            zaxis: {{...axisBase, title:'Z downward (mm)', range:[bounds[2][1],bounds[2][0]]}},
            aspectmode:'data', camera:{{eye:{{x:1.45,y:1.45,z:0.95}}}},
            bgcolor:transparent
          }}
        }};
        const config = {{responsive:true, displaylogo:false, modeBarButtonsToRemove:['toImage','sendDataToCloud']}};
        Plotly.react(plot, traces, layout, config);
        const errors = ['transformer','mlp','physics'].map(key => `${{names[key]}} ${{errorMean(data[key][index], truthShape).toFixed(1)}} mm`);
        detail.textContent = `Pull ${{data.pulls[index].toFixed(2)}} mm · all-disk mean error: ${{errors.join(' · ')}}`;
      }}

      slider.addEventListener('input', render);
      root.querySelectorAll('.viz-legend button').forEach((button) => {{
        button.addEventListener('click', () => {{
          const key = button.dataset.series;
          visible[key] = !visible[key];
          button.setAttribute('aria-pressed', String(visible[key]));
          render();
        }});
      }});
      render();
    }})();
  </script>
</div>
'''
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(fragment, encoding="utf-8")
    print(OUTPUT)
    print(OUTPUT.stat().st_size)


if __name__ == "__main__":
    main()
