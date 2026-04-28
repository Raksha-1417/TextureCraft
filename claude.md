# CLAUDE.md

## Project Title
TextureCraft: Hybrid Generative and Procedural Material Synthesis Pipeline

## Project Objective
Build a research-grade, portfolio-quality AI + computer graphics system that converts text prompts into realistic material textures, generates procedural shader graphs, applies them to UV-mapped 3D assets in Blender, and evaluates quality using perceptual and rendering-based metrics.

This should be designed like a serious generative graphics research prototype suitable for companies like Dassault Systèmes.

---

## Product Vision
This is NOT a simple text-to-image app.

This is a hybrid material intelligence pipeline combining:

- Generative AI texture synthesis
- Procedural material generation
- Shader graph automation
- Computer graphics workflows
- UV mapping integration
- Material quality evaluation

End-to-end pipeline:

Text Prompt
→ Material Property Parsing
→ PBR Texture Generation
→ Procedural Shader Graph Synthesis
→ Blender UV Mapping Integration
→ Quality Evaluation
→ Rendered Outputs

---

# Tech Stack

## Core AI
Use:

- Python
- PyTorch
- Hugging Face Diffusers
- Stable Diffusion XL
- LangChain for prompt orchestration
- OpenAI or open-source LLM for material reasoning

---

## Graphics
Use:

- Blender
- Blender Python API
- Shader Nodes
- PBR material workflows
- UV mapping and unwrapping
- Texture sampling and filtering concepts
- Mipmapping awareness where relevant

---

## Optional Libraries
Use when appropriate:

- OpenCV
- NumPy
- CLIP for prompt alignment scoring
- Pillow
- FastAPI for APIs
- Streamlit or React frontend for demo interface

---

# Required Modules

## Module 1 — Material Prompt Intelligence
Build prompt parser that converts:

"Weathered copper with green oxidation"

into structured material parameters:

- material category
- roughness
- metallicity
- surface defects
- procedural pattern hints

Use LLM reasoning for parsing.

---

## Module 2 — Generative Texture Synthesis
Generate physically based material maps:

- Albedo
- Roughness
- Metallic
- Normal maps

Use text prompts to generate material textures.

Support:
- metals
- wood
- marble
- fabric
- industrial surfaces

Include tileability considerations.

---

## Module 3 — Procedural Material Copilot
Generate procedural shader graphs automatically.

Given a prompt:
"Aged marble with gold veins"

Generate Blender node graph logic.

Support:
- Noise textures
- Voronoi
- Color ramps
- Principled BSDF workflows

Use Blender Python scripting for automation.

This is a major innovation point.

---

## Module 4 — Blender Integration
Create Blender pipeline that:

- imports generated texture maps
- applies materials to UV mapped assets
- supports sample objects:
  - spheres
  - product models
  - industrial CAD-like components

Include rendering pipeline.

---

## Module 5 — Evaluation Framework
Implement quality evaluation based on:

Visual Quality:
- realism
- artifacts
- seam consistency
- tileability

Prompt Alignment:
- CLIP similarity
- semantic consistency

Rendering Metrics:
- material plausibility
- PBR coherence

Produce quality score reports.

---

# Architecture Requirements
Design modular architecture:

TextureCraft/
├── prompt_parser/
├── texture_generator/
├── shader_copilot/
├── blender_pipeline/
├── evaluation/
├── data/
├── renders/
├── notebooks/
└── app/

Use clean engineering structure.

---

# UI / Interface Requirements
Design premium research-tool style interface.

Should feel like advanced material authoring software.

Inspired by:
- Adobe Substance style workflows
- industrial simulation tools
- research visualization platforms

UI should include:
- Prompt panel
- Material preview panel
- Shader graph viewer
- UV preview section
- Evaluation dashboard
- Render gallery

Make interface elegant, minimal, technical, professional.

Avoid toy/chatbot aesthetics.

---

# Deliverables
Generate:

1. Full codebase
2. README
3. Architecture diagram
4. Example datasets
5. Demo prompts
6. Sample rendered outputs
7. Evaluation examples
8. Deployment-ready setup
9. Docker support

---

# Research-Level Features
Include novelty-oriented ideas where useful:

- Hybrid generative + procedural materials
- Material style transfer
- Multi-material blending
- Texture variation generation
- Material retrieval suggestions
- Future digital twin integration ideas

Emphasize innovation.

---

# Coding Expectations
Write production-quality code:

- modular
- documented
- reproducible
- research-grade
- extensible

Use clean Python engineering practices.

---

# Important Focus
Prioritize:

1. Generative material synthesis
2. Procedural shader automation
3. Blender UV integration
4. Quality evaluation
5. Strong visual sophistication
6. Research-project feel

This should feel closer to a publishable prototype than a student assignment.

---

# Output Goal
Build this as if preparing:
- portfolio flagship project
- AI graphics internship showcase
- research prototype demo

Target impression:
“Serious generative graphics system.”
