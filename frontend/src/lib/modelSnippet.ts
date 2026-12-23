/** Python that runs the downloaded bundle, with this model's size and classes filled in. */
export function modelSnippet(height: number | string, width: number | string, classes: string[]) {
  return `# 1. Download the bundle and unzip it
# 2. pip install torch Pillow
# 3. Run this from inside the unzipped folder
from predict import load, predict

# Images are converted to RGB and resized to ${height} x ${width} for you.
# Classes, in order: ${JSON.stringify(classes)}
model = load()
for name, score in predict(model, "your-image.png"):
    print(f"{name}: {score:.1%}")
`
}
