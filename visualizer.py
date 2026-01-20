# token_visualizer_gradio.py
import math
import networkx as nx
import matplotlib.pyplot as plt
from typing import List, Dict
from openai import OpenAI
from dotenv import load_dotenv
import gradio as gr

# Charge les variables d'environnement pour OpenAI
load_dotenv(override=True)

# --------------------------
# Classe TokenPredictor
# --------------------------
class TokenPredictor:
    def __init__(self, model_name: str = "gpt-4.1-mini"):
        # Initialise le client OpenAI
        self.client = OpenAI()
        self.model_name = model_name

    def predict_tokens(self, prompt: str, max_tokens: int = 50) -> List[Dict]:
        """
        Génère les tokens un par un et retourne les probabilités.
        """
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0,  # Utilise temperature 0 pour sortie déterministe
            logprobs=True,  # Récupère les log-probabilités
            top_logprobs=3,  # Top 3 alternatives
            stream=True  # Stream de la réponse
        )

        predictions = []

        # Parcourt chaque chunk reçu
        for chunk in response:
            choice = chunk.choices[0]
            # Sécurisation si pas de contenu ou logprobs
            if not getattr(choice.delta, "content", None) or not getattr(choice, "logprobs", None):
                continue

            token = choice.delta.content
            # logprobs pour ce token
            logprobs_list = choice.logprobs.content if hasattr(choice.logprobs, "content") else []
            if not logprobs_list:
                continue

            top_logprobs = logprobs_list[0].top_logprobs
            if not top_logprobs:
                continue

            logprob_dict = {item.token: item.logprob for item in top_logprobs}

            top_prob = logprob_dict.get(token, 0)

            # Calcul des alternatives
            alternatives = [
                (alt_token, math.exp(alt_prob))
                for alt_token, alt_prob in logprob_dict.items()
                if alt_token != token
            ]
            alternatives.sort(key=lambda x: x[1], reverse=True)

            # Stocke la prédiction et ses alternatives
            predictions.append({
                "token": token,
                "probability": math.exp(top_prob),
                "alternatives": alternatives[:2]  # Garde top 2 alternatives
            })

        return predictions

# --------------------------
# Création du graphe
# --------------------------
def create_token_graph(model_name: str, predictions: List[Dict]) -> nx.DiGraph:
    """
    Crée un graphe orienté montrant la séquence de tokens et les alternatives.
    """
    G = nx.DiGraph()

    # Node de départ
    G.add_node("START", token=model_name, prob="START", color="lightgreen", size=4000)

    # Crée les nodes principaux dans l'ordre
    for i, pred in enumerate(predictions):
        token_id = f"t{i}"
        G.add_node(token_id, token=pred["token"], prob=f"{pred['probability']*100:.1f}%", color="lightblue", size=6000)
        # Connecte le node au précédent
        G.add_edge("START" if i == 0 else f"t{i-1}", token_id)

        # Ajout des alternatives légèrement décalées
        for j, (alt_token, alt_prob) in enumerate(pred["alternatives"]):
            alt_id = f"t{i}_alt{j}"
            G.add_node(alt_id, token=alt_token, prob=f"{alt_prob*100:.1f}%", color="lightgray", size=6000)
            parent = "START" if i==0 else f"t{i-1}"
            G.add_edge(parent, alt_id)

    # Node de fin
    last_id = f"t{len(predictions)-1}" if predictions else "START"
    G.add_node("END", token="END", prob="100%", color="red", size=6000)
    G.add_edge(last_id, "END")

    return G

# --------------------------
# Visualisation du graphe
# --------------------------
def visualize_predictions(G: nx.DiGraph):
    """
    Visualise le graphe des tokens avec layout vertical et alternatives à gauche/droite.
    Corrige le padding/margin blanc en haut et en bas.
    """
    plt.figure(figsize=(14, max(6, len(G.nodes())*0.5)))

    pos = {}
    spacing_y = 5  # Espacement vertical entre tokens principaux
    spacing_x = 5  # Espacement horizontal pour alternatives

    # Positionne les tokens principaux en ligne verticale
    main_nodes = [n for n in G.nodes() if "_alt" not in n]
    for i, node in enumerate(main_nodes):
        pos[node] = (0, -i*spacing_y)  # Centre vertical

    # Positionne les alternatives
    for node in G.nodes():
        if "_alt" in node:
            main_token = node.split("_")[0]
            alt_num = int(node.split("_alt")[1])
            if main_token in pos:
                x_offset = -spacing_x if alt_num == 0 else spacing_x  # gauche / droite
                pos[node] = (x_offset, pos[main_token][1] + 0.05)

    # Dessine les nodes
    node_colors = [G.nodes[node]["color"] for node in G.nodes()]
    node_sizes = [G.nodes[node]["size"] for node in G.nodes()]
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes)
    nx.draw_networkx_edges(G, pos, edge_color="gray", arrows=True, arrowsize=20, alpha=0.7)
    # Ajoute les labels avec token + probabilité
    labels = {node: f"{G.nodes[node]['token']}\n{G.nodes[node]['prob']}" for node in G.nodes()}
    nx.draw_networkx_labels(G, pos, labels, font_size=14)

    # Ajuste les limites pour éviter trop de marge blanche
    y_values = [y for x, y in pos.values()]
    x_values = [x for x, y in pos.values()]
    margin_y = 1  # marge verticale réduite
    margin_x = 2  # marge horizontale
    plt.xlim(min(x_values) - margin_x, max(x_values) + margin_x)
    plt.ylim(min(y_values) - margin_y, max(y_values) + margin_y)

    plt.axis("off")
    plt.tight_layout()  # Ajuste automatiquement pour réduire le padding
    return plt

# --------------------------
# Fonction pour Gradio
# --------------------------
def run_visualizer(prompt, max_tokens=30):
    """
    Fonction appelée par Gradio pour générer le graphe.
    """
    predictor = TokenPredictor()  # modèle fixé à gpt-4.1-mini
    predictions = predictor.predict_tokens(prompt, max_tokens=max_tokens)
    G = create_token_graph(predictor.model_name, predictions)
    plt = visualize_predictions(G)
    plt.show()  # Affiche dans la fenêtre matplotlib (optionnel)
    return plt.gcf()  # Renvoie la figure à Gradio

# --------------------------
# Interface Gradio
# --------------------------
with gr.Blocks() as demo:
    gr.Markdown("## Token Visualizer pour LLMs")
    prompt_input = gr.Textbox(label="Prompt", value="Explique pourquoi le ciel est bleu")
    max_tokens_input = gr.Slider(1, 100, value=30, step=1, label="Max Tokens")
    output_plot = gr.Plot()
    btn = gr.Button("Générer")
    btn.click(run_visualizer, inputs=[prompt_input, max_tokens_input], outputs=[output_plot])

demo.launch()
