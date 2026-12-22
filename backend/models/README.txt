The four Linear Probe files:

  medium_probe.json
  color_probe.json
  theme_probe.json
  style_probe.json

They are already included. To export them again:
1. Open ArtBoxModels_V3.ipynb in Colab.
2. Run the last cell, "Export for the web app" (it works in a new session).
3. Download the four *_probe.json files from
   Google Drive > ArtBox_Experiment_V2 > website_models
4. Copy them into this folder and restart the app.

Without these files the app still works: the affected feature falls back to
CLIP zero-shot (V1 prompts), and the Features page shows which method was used.
