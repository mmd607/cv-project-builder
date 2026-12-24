# Trial runs

Each folder in `results/` holds the config, the split sizes and the measured numbers of one project made with this skill.
Everything ran on one Windows 11 laptop (RTX 4050, 6 GB; Python 3.13, torch 2.11).

| Folder | Data | Repeat it |
|---|---|---|
| `belt-counter` | synthetic, `make_belt_data.py` | generate into `data/`, use the config |
| `bearing-inspection` | synthetic, `make_bearing_data.py` | generate into `data/`, use the config |
| `part-inspection` | synthetic, `make_surface_data.py` (needs the visual-inspection-ai repository) | same |
| `fracture-classifier`, `fracture-finder`, `fracture-outline` | [FracAtlas](https://doi.org/10.6084/m9.figshare.22363012), not included | download, set `data.root` |
| `car-counter` | the author's traffic clip, not included | any traffic video |

FracAtlas (Abedeen et al., *Scientific Data*, 2023) is described as CC BY 4.0 in secondary sources, but the figshare API
returned no licence when this was checked. Confirm the terms on the dataset page before using it.
