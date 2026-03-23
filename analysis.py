
import pandas as pd
import numpy as np
import nltk
from nltk.tokenize import sent_tokenize
from textblob import TextBlob
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ttest_ind
import warnings
#This code will help us to configure the environment for our project. Ignore the warning message in the terminal.
# Here we have used Punkt tokenizer to split text into sentences.
#Download additional tokenization tables used by NLTK internally.The quiet=True option is to Download it silently without printing messages


warnings.filterwarnings("ignore")
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

# ========================= MODULE 1: Robot Detector =========================
#In this step we load the GPT-2 language model. 
# The tokenizer converts text into tokens that the model can understand.
#We are not training it, so we have to set the model to evaluation mode.

print("Loading GPT-2 model... (first time may take 1-2 minutes)")
model = GPT2LMHeadModel.from_pretrained('gpt2')
tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
model.eval()

# Now we will use a function to calculate perplexity of a given text.
# Our string must have some length as we can not perform any operation on   #empty strings. 
# So, this line is to check this.


def calculate_perplexity(text):
    if not isinstance(text, str) or len(text.strip()) < 10:
        return np.nan
    
    
     # Below line of code will convert text into tokens.
# We have set the limit to 512 tokens to make our calculation fast and to
 #avoid memory issues.

    try:
        inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=512)
        with torch.no_grad():
            outputs = model(**inputs, labels=inputs.input_ids)
            loss = outputs.loss
        return torch.exp(loss).item()
    except:
        return np.nan


def calculate_burstiness(text):
    if not isinstance(text, str):
        return 0.0
    sentences = sent_tokenize(text)
    if len(sentences) < 2:
        return 0.0
    lengths = [len(s.split()) for s in sentences]
    mean_len = np.mean(lengths)
    std_len = np.std(lengths)
    return std_len / mean_len if mean_len > 0 else 0.0

# ========================= MODULE 2: Emotional Thermometer =========================
def get_emotion_score(text):
    if not isinstance(text, str):
        return {'polarity': 0.0, 'subjectivity': 0.0}
    blob = TextBlob(text)
    return {
        'polarity': blob.sentiment.polarity,
        'subjectivity': blob.sentiment.subjectivity
    }
    
# Here polarity is mesured from -1 to +1. -1 means highly negative and +1 means highly positive.
# ========================= MAIN PIPELINE =========================
print("Loading dataset...")

df = pd.read_csv('AI_Human.csv')

print("Detected columns:", list(df.columns))

# ---- Auto-detect TEXT column ----
text_col = None
for col in df.columns:
    if col.lower() in ['text', 'content', 'sentence', 'review']:
        text_col = col
        break

# If not found, assume first column is text
if text_col is None:
    text_col = df.columns[0]

# ---- Auto-detect LABEL column ----
label_col = None
for col in df.columns:
    if col.lower() in ['label', 'generated', 'class', 'target']:
        label_col = col
        break

if label_col is None:
    label_col = df.columns[1]

print(f"Using TEXT column: {text_col}")
print(f"Using LABEL column: {label_col}")

# Clean data
df = df[[text_col, label_col]].dropna()
df[label_col] = pd.to_numeric(df[label_col], errors='coerce')
df = df.dropna()

# Safe sampling
sample_size = min(40, df[label_col].value_counts().min())

human_texts = df[df[label_col] == 0][text_col].sample(sample_size, random_state=42).tolist()
ai_texts = df[df[label_col] == 1][text_col].sample(sample_size, random_state=42).tolist()

print(f"✅ Dataset loaded: {len(human_texts)} Human + {len(ai_texts)} AI")

# ========================= METRIC CALCULATION =========================
data = []

for label_name, texts in [('Human', human_texts), ('AI', ai_texts)]:
    print(f"Processing {label_name} texts...")
    for text in texts:
        perp = calculate_perplexity(text)
        burst = calculate_burstiness(text)
        sent = get_emotion_score(text)

        data.append({
            'label': label_name,
            'perplexity': perp,
            'burstiness': burst,
            'polarity': sent['polarity'],
            'subjectivity': sent['subjectivity']
        })

results_df = pd.DataFrame(data)

# ========================= SUMMARY TABLE =========================
summary = results_df.groupby('label').agg({
    'perplexity': ['mean', 'std'],
    'burstiness': ['mean', 'std'],
    'polarity': ['mean', 'std'],
    'subjectivity': ['mean', 'std']
}).round(3)

print("\n📊 SUMMARY TABLE:\n")
print(summary)

# ========================= T-TEST =========================
human_perp = results_df[results_df['label']=='Human']['perplexity'].dropna()
ai_perp = results_df[results_df['label']=='AI']['perplexity'].dropna()

if len(human_perp) > 1 and len(ai_perp) > 1:
    t_perp, p_perp = ttest_ind(human_perp, ai_perp)
    print(f"\nPerplexity t-test p-value: {p_perp:.5f}")
else:
    print("\nNot enough data for t-test.")




# ========================= t-SNE VISUAL =========================

# Our below python code will generate a 2D visualization of our text data using t-SNE.
# It is an algorithm that helps us to visualize high-dimensional data  into a low-dimensional (usually 2D) space.
# At the same time it preserves all of its features. 



print("Generating optimized t-SNE visualization...")

from sklearn.decomposition import PCA


#Here PCA and TSNE are scikit-learn classes.PCA is used for reducing dimensions and TSNE is used for  visualization.
# Then we have TfidfVectorizer. This helps us to converts text into numerical feature vectors.
# And finally we have two more libraries Matplotlib and Seaborn. They are used to plot the visualization.


#  In below code corpus means body of text.Here we have corpus with one containing human-written texts 
#  and the other which we have has AI-generated texts.We will assume both texts are string.



corpus = human_texts + ai_texts
labels_vis = ['Human']*len(human_texts) + ['AI']*len(ai_texts)

# Here feature size further  reduced 
vectorizer = TfidfVectorizer(max_features=300, stop_words='english')
X_sparse = vectorizer.fit_transform(corpus)

# Convert to dense AFTER reducing dimension with PCA
print("Applying PCA pre-reduction...")
pca = PCA(n_components=30, random_state=42)
X_reduced = pca.fit_transform(X_sparse.toarray())



#Here we have n_components=2. This is to project the data into 2D space.
# We have kept perplexity as15. It is just to balances local and global aspects of the data.
#It is roughly related to the number of neighbors considered.
# We have set auto as default for learning_rate because it Self-adapts to  data size.
# Here in  method we have'barnes_hut'. It is used  because it speeds up t-SNE significantly for large dataset.
print("Running t-SNE...")
tsne = TSNE(
    n_components=2,
    perplexity=15,          # lower for small dataset
    max_iter=400,           # fewer iterations
    learning_rate='auto',
    init='pca',             # much faster convergence
    method='barnes_hut',    # critical for speed
    random_state=42
)

vis_data = tsne.fit_transform(X_reduced)

plt.figure(figsize=(12, 8))
sns.scatterplot(
    x=vis_data[:,0],
    y=vis_data[:,1],
    hue=labels_vis,
    palette=['red', 'blue'],
    s=60,
    alpha=0.7
)

plt.title('t-SNE: Human vs AI Text')
plt.xlabel('Dimension 1')
plt.ylabel('Dimension 2')
plt.savefig('tsne_visual_proof.png', dpi=300, bbox_inches='tight')
plt.show()
# ========================= SAVE FILES =========================
summary.to_csv('results_summary.csv')
results_df.to_csv('full_metrics.csv', index=False)

print("All plots and tables saved successfully!")
print("Files created:")
print(" - tsne_visual_proof.png")
print(" - results_summary.csv")
print(" - full_metrics.csv")