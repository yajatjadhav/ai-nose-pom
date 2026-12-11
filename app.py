import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gradio as gr
from rdkit import Chem
from rdkit.Chem import Draw
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with open("tasks.json") as f:
    TASKS = json.load(f)

ATOM_LIST = [
    "C", "N", "O", "S", "F", "Si", "P", "Cl", "Br", "Mg", "Na", "Ca", "Fe", "As", "Al", "I", "B", "V", "K", "Tl",
    "Yb", "Sb", "Sn", "Ag", "Pd", "Co", "Se", "Ti", "Zn", "H", "Li", "Ge", "Cu", "Au", "Ni", "Cd", "In", "Mn", "Zr",
    "Cr", "Pt", "Hg", "Pb", "Unknown"
]

def one_hot(val, allowed):
    vec = [0] * (len(allowed) + 1)
    vec[allowed.index(val) if val in allowed else -1] = 1
    return vec

def smiles_to_graph(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    atom_feats = []
    for atom in mol.GetAtoms():
        feat = (
            one_hot(atom.GetSymbol(), ATOM_LIST) +
            one_hot(atom.GetDegree(), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) +
            one_hot(atom.GetImplicitValence(), [0, 1, 2, 3, 4, 5, 6]) +
            one_hot(atom.GetFormalCharge(), [-3, -2, -1, 0, 1, 2, 3]) +
            one_hot(atom.GetNumRadicalElectrons(), [0, 1, 2]) +
            one_hot(str(atom.GetHybridization()), ["SP", "SP2", "SP3", "SP3D", "SP3D2"]) +
            [int(atom.GetIsAromatic())] +
            one_hot(atom.GetTotalNumHs(), [0, 1, 2, 3, 4])
        )
        feat = (feat + [0] * 134)[:134]
        atom_feats.append(feat)

    edges, edge_feats = [], []
    bond_types = [
        Chem.rdchem.BondType.SINGLE, Chem.rdchem.BondType.DOUBLE,
        Chem.rdchem.BondType.TRIPLE, Chem.rdchem.BondType.AROMATIC
    ]
    for bond in mol.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        b_feat = one_hot(bond.GetBondType(), bond_types)[:4] + [int(bond.GetIsConjugated()), int(bond.IsInRing())]
        edges.extend([[u, v], [v, u]])
        edge_feats.extend([b_feat, b_feat])

    x = torch.tensor(atom_feats, dtype=torch.float32, device=device)
    ei = torch.tensor(edges, dtype=torch.long, device=device).t().contiguous() if edges else torch.zeros((2, 0), dtype=torch.long, device=device)
    ea = torch.tensor(edge_feats, dtype=torch.float32, device=device) if edge_feats else torch.zeros((0, 6), dtype=torch.float32, device=device)
    return x, ei, ea

class PurePyTorchPOM(nn.Module):
    def __init__(self, node_dim=134, edge_dim=6, hidden_dim=128, pom_dim=256, num_tasks=138, steps=4):
        super().__init__()
        self.node_in = nn.Linear(node_dim, hidden_dim)
        self.edge_in = nn.Linear(edge_dim, hidden_dim)
        self.msg_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.steps = steps
        self.pom_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 392),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(392, pom_dim),
            nn.ReLU()
        )
        self.classifier = nn.Linear(pom_dim, num_tasks)

    def forward(self, x, edge_index, edge_attr, batch_idx, return_embedding=False):
        h = F.relu(self.node_in(x))
        if edge_index.shape[1] > 0:
            e = F.relu(self.edge_in(edge_attr))
            src, dst = edge_index[0], edge_index[1]
            for _ in range(self.steps):
                msgs = self.msg_mlp(torch.cat([h[src], e], dim=-1))
                agg = torch.zeros_like(h)
                agg.index_add_(0, dst, msgs)
                h = self.gru(agg, h)

        num_graphs = batch_idx.max().item() + 1
        mean_pool = torch.zeros((num_graphs, h.shape[1]), device=h.device)
        mean_pool.index_add_(0, batch_idx, h)
        counts = torch.bincount(batch_idx, minlength=num_graphs).unsqueeze(-1).clamp(min=1)
        mean_pool = mean_pool / counts

        max_pool = torch.full((num_graphs, h.shape[1]), -1e9, device=h.device)
        max_pool.scatter_reduce_(0, batch_idx.unsqueeze(-1).expand_as(h), h, reduce="amax", include_self=True)

        pom_embedding = self.pom_head(torch.cat([mean_pool, max_pool], dim=-1))
        logits = self.classifier(pom_embedding)
        return (logits, pom_embedding) if return_embedding else logits

model = PurePyTorchPOM(num_tasks=len(TASKS)).to(device)
model.load_state_dict(torch.load("pom_mpnn_weights.pt", map_location=device))
model.eval()

PRESETS = {
    "Custom SMILES": "",
    "Vanillin (Vanilla Bean)": "O=Cc1ccc(O)cc1",
    "D-Limonene (Sweet Orange)": "CC1=CCC(CC1)C(=C)C",
    "L-Menthol (Peppermint)": "CC1CCC(C(C1)O)C(C)C",
    "Eugenol (Clove Spice)": "COc1cc(CC=C)ccc1O",
    "2-Acetylpyrazine (Roasted Coffee/Popcorn)": "CC(=O)c1cnccn1",
    "Isoamyl Acetate (Banana)": "CC(C)CCOC(=O)C",
    "Cinnamaldehyde (Cinnamon)": "O=CC=Cc1ccccc1"
}

def analyze_aroma(preset_choice, custom_smiles, blend_smiles, blend_ratio):
    smiles_1 = custom_smiles.strip() if preset_choice == "Custom SMILES" else PRESETS[preset_choice]
    if not smiles_1:
        return None, None, "Please select a preset or enter a valid SMILES string."
    mol1 = Chem.MolFromSmiles(smiles_1)
    if mol1 is None:
        return None, None, f"Invalid primary SMILES: `{smiles_1}`"

    def get_pred(smi):
        x, ei, ea = smiles_to_graph(smi)
        b_idx = torch.zeros(x.shape[0], dtype=torch.long, device=device)
        with torch.no_grad():
            logits, emb = model(x, ei, ea, b_idx, return_embedding=True)
            probs = torch.sigmoid(logits)[0].cpu().numpy()
        return probs, emb[0].cpu().numpy()

    probs1, emb1 = get_pred(smiles_1)
    blend_smi = blend_smiles.strip()
    if blend_smi:
        mol2 = Chem.MolFromSmiles(blend_smi)
        if mol2 is None:
            return None, None, f"Invalid blend SMILES: `{blend_smi}`"
        probs2, emb2 = get_pred(blend_smi)
        w = blend_ratio / 100.0
        blended_emb = torch.tensor((1 - w) * emb1 + w * emb2, dtype=torch.float32).unsqueeze(0).to(device)
        with torch.no_grad():
            final_probs = torch.sigmoid(model.classifier(blended_emb))[0].cpu().numpy()
        mol_img = Draw.MolsToGridImage(
            [mol1, mol2], molsPerRow=2, subImgSize=(300, 260),
            legends=[f"Primary ({100-blend_ratio}%)", f"Blend ({blend_ratio}%)"]
        )
    else:
        final_probs = probs1
        mol_img = Draw.Mol2Image(mol1, size=(420, 300))

    top_idx = np.argsort(final_probs)[::-1][:8]
    labels = [TASKS[i] for i in top_idx][::-1]
    scores = [final_probs[i] * 100 for i in top_idx][::-1]

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(6.5, 3.8), facecolor="#0b0f19")
    ax.set_facecolor("#0b0f19")
    bars = ax.barh(labels, scores, color="#38bdf8", height=0.6)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Predicted Scent Confidence (%)", color="#cbd5e1", fontsize=10)
    ax.set_title("Principal Odor Map (POM) Olfactory Profile", color="#f8fafc", fontsize=12, pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    for bar, score in zip(bars, scores):
        ax.text(score + 1.5, bar.get_y() + bar.get_height()/2, f"{score:.1f}%", va="center", color="#e2e8f0", fontsize=9)
    plt.tight_layout()

    summary = "\n".join([f"- **{TASKS[i]}**: {final_probs[i]*100:.1f}%" for i in top_idx[:5]])
    return mol_img, fig, f"### Top Predicted Scent Notes\n{summary}"

theme = gr.themes.Monochrome(primary_hue="sky", neutral_hue="slate")
with gr.Blocks(theme=theme, title="AI Nose — Principal Odor Map") as demo:
    gr.Markdown("# 🧪 AI Nose: Molecular Odor Predictor (POM-MPNN)")
    gr.Markdown("Predict human olfactory descriptors from chemical structures (SMILES) or blend molecules in 256-dim Principal Odor Map space.")
    with gr.Row():
        with gr.Column(scale=1):
            preset = gr.Dropdown(choices=list(PRESETS.keys()), value="Vanillin (Vanilla Bean)", label="1. Choose a Molecule Preset")
            custom_smi = gr.Textbox(label="Or Enter Custom SMILES", placeholder="e.g., CC(=O)Oc1ccccc1C(=O)O")
            gr.Markdown("### FakeNose Aroma Blender (Optional)")
            blend_smi = gr.Textbox(label="Second Molecule SMILES to Blend", placeholder="e.g., CC(=O)c1cnccn1")
            blend_pct = gr.Slider(0, 100, value=50, step=5, label="Blend Ratio (% of Second Molecule)")
            run_btn = gr.Button("Analyze Scent Profile", variant="primary")
        with gr.Column(scale=1):
            mol_out = gr.Image(label="2D Molecular Structure")
            chart_out = gr.Plot(label="Olfactory Descriptor Probabilities")
            text_out = gr.Markdown()

    run_btn.click(analyze_aroma, inputs=[preset, custom_smi, blend_smi, blend_pct], outputs=[mol_out, chart_out, text_out])

demo.launch()
