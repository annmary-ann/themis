---
title: Themis
emoji: ⚖️
colorFrom: indigo
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
short_description: Indian Supreme Court research; every citation verified
---

# Themis on a free Hugging Face Space

**Themis** answers legal research questions from Indian Supreme Court judgments (2015-2024). Every sentence cites a numbered paragraph and is checked against it; unsupported sentences are removed before you see the answer. Source, method and results: [github.com/annmary-ann/themis](https://github.com/annmary-ann/themis).

This Space runs the whole thing in one container on the **free CPU tier** (2 vCPU, 16 GB RAM): Postgres with pgvector, the local model qwen2.5:3b through Ollama, and the Themis API and page. Nothing calls a paid service, so it can't cost anything.

- **Saved answers open at once.** A few example questions under the box show answers recorded through the same pipeline (unedited, labelled with the date and model); their citations open live.
- **Live answers are slow.** They take several minutes on 2 shared CPUs, and Ollama answers one question at a time, so others wait their turn. The page shows each step as it happens.
- **Limits:** 2 questions per minute and 60 searches per minute per visitor.
- **Sleeps when idle.** Free Spaces pause after 48 hours without visitors; the first visit after that takes a minute to wake up.
- Research tool, not legal advice. Data: CC-BY-4.0, Indian Supreme Court Judgments dataset (Dattam Labs) on AWS Open Data.

---

## Deploying it (for the maintainer)

1. Create a free account at https://huggingface.co, then **New Space**: any name, SDK **Docker**, hardware **CPU basic (free)**, public.
2. Put four files in the Space repository: this `README.md` and the `Dockerfile`, `build-data.sh` and `start.sh` from `deploy/huggingface/` in the Themis repo:
   ```bash
   git clone https://huggingface.co/spaces/<user>/<space> && cd <space>
   cp <themis>/deploy/huggingface/{README.md,Dockerfile,build-data.sh,start.sh} .
   git add . && git commit -m "Themis" && git push
   ```
3. The Space builds the image itself: it clones Themis at the tag in `THEMIS_REF` (default `v1.0.0`), restores the corpus snapshot from the GitHub release, and pulls qwen2.5:3b, about 2.7 GB of downloads for an image of roughly 4.5 GB. The build takes 15 to 20 minutes on a fast connection; then the page is at `https://<user>-<space>.hf.space`.

To update, change `THEMIS_REF` in the Dockerfile and push. To try the same image locally first:

```bash
docker build --build-context themis=. -f deploy/huggingface/Dockerfile -t themis-space deploy/huggingface
docker run --rm -p 7860:7860 themis-space     # http://localhost:7860
```
