# Token Visualizer 🔍

![Token Graph](https://drive.google.com/uc?export=view&id=1DejH6xRdq8FJHtOBVZhTq5IJRDAmIGLc)


An experimental tool to explore what happens **under the hood of Large Language Models (LLMs)**.  
Token Visualizer takes a sentence as input, generates tokens one by one, and displays the **probabilities of the three most likely next tokens** in an interactive chart.

---

## Description

**English:**

Token Visualizer is an educational and exploratory tool designed to demystify how language models generate text. By visualizing the token generation process step-by-step, users can see not only which tokens the model selects, but also what alternative tokens were considered and their associated probabilities. This provides unique insight into the decision-making process of LLMs, making it easier to understand model behavior, biases, and reasoning patterns.

**Français:**

Token Visualizer est un outil éducatif et exploratoire conçu pour démystifier le fonctionnement des modèles de langage. En visualisant le processus de génération de tokens étape par étape, les utilisateurs peuvent voir non seulement quels tokens le modèle sélectionne, mais aussi quelles alternatives ont été envisagées et leurs probabilités associées. Cela offre un aperçu unique du processus de décision des LLMs, facilitant la compréhension du comportement, des biais et des schémas de raisonnement du modèle.

---

## Features

- **User prompt input** with token-by-token generation
- **Interactive chart** displaying:
  - Each generated token
  - The probability associated with each selected token
  - The two most probable alternatives for each token
- **Clear visualization** of the model's generation flow to understand its choices and behavior
- Real-time exploration of LLM decision-making processes

---

## Installation

1. Clone this repository:
```bash
git clone https://github.com/your-username/token-visualizer.git
cd token-visualizer
```

2. Install uv from astral and then dependencies:
```bash
uv sync
```

3. Configure your API key (if applicable):
```bash
# Edit .env with your API credentials
```

4. Run the application:
```bash
uv run visualizer.py
```

---

## Usage

1. Enter a prompt in the input field
2. Click "Generate" to start the token-by-token generation
3. Watch :
   - Selected tokens (main path)
   - Alternative tokens with their probabilities
4. Explore different prompts to see how the model's behavior changes

---
