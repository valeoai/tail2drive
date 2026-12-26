# Animal models (CBAnimals pack)

The eight animals of the `CBAnimals` content pack are converted from public models. All of them are CC0 (public domain
dedication), as stated on their source pages (checked 26 November and 26 December 2026), so they can be modified and
redistributed. CC0 does not require attribution; we credit the authors anyway.

| Animal | Author | Source page | Archive | Height used | Animation in the original |
|---|---|---|---|---|---|
| Cow | Quaternius | [Farm animal pack](https://opengameart.org/content/lowpoly-animated-farm-animal-pack) | `Farm Animals by @Quaternius.zip` | 1.6 m | walk, idle |
| Horse | Quaternius | same pack | same archive | 1.9 m | walk, idle |
| Sheep | Quaternius | same pack | same archive | 1.0 m | idle, jump (no walk) |
| Pig | Quaternius | same pack | same archive | 0.85 m | idle, jump (no walk) |
| Dog | Quaternius | [Animal Pack Vol. 2](https://opengameart.org/content/animated-animales-low-poly) | `Animal Pack Vol.2 by @Quaternius.zip` | 0.6 m | walk, idle |
| Wolf | Quaternius | same pack | same archive | 0.85 m | walk, idle |
| Fox | Quaternius | [5 low poly animals](https://opengameart.org/content/5-low-poly-animals) | `Animals Pack by Quaternius.zip` | 0.5 m | walk only |
| Deer | crownjoshua | [Deer, low poly, rigged](https://opengameart.org/content/deer-low-poly-rigged) | `Deer(Updated).zip` | 1.6 m | simple rig in the `.blend` file, no walk |

The dog, wolf and fox ship without colours. The conversion scripts set them (`COLOURS`): a brown dog, a grey wolf, a
red-orange fox with a cream chest and tail tip.

## How they are used in Tail2Drive

The content packs hold static props only, so the pack has no skeletal meshes: the rigs are removed. Each animal comes
as a whole mesh (`static.prop.cow`) and as a body with four separate legs (`static.prop.cowbody`,
`static.prop.cowleglf`, ...). `Articulated` in [`corner_scenario.py`](../../scenarios/corner_scenario.py) moves the body
and swings each leg about its hip as the animal walks. [`articulated.json`](../../scenarios/articulated.json) gives each
hip, the bounding box and the stride.

To build rigged versions, start from the original archives rather than from the pack.

## Scripts

They run in headless Blender and read the original OBJ and FBX files, never the `.blend` files, which can carry scripts.

- `convert_animals.py`: the whole meshes, without the rig, in rest pose, scaled to the heights above, body along +X,
  standing on z = 0.
- `split_animals.py`: the body and the four legs, and `articulated.json`.
- `bake_animals.py`: helpers used by `split_animals.py`. It can also bake walk and idle cycles to one mesh per pose. The
  benchmark does not use these poses, because swapping them smeared under the cameras' motion blur.
