Project Structure

The project contains some important files:

analysis.py → This is main code file containing all processing and analysis.

meta_analysis.py → it is used to generate the forest plot.

AI_Human.csv → Input file in csv format which I have downloaded it from kaggle.

results_summary.csv → This file contains results.

full_metrics.csv → This file contain details metrices.

tsne_visual_proof.png → Visualization 

forest_plot.png → this is meta-analysis graph.

how to run analysis.py 
1. how to setup environment.

First, please import the all required libraries, such as pandas, numpy, nltk, transformers, sklearn, etc. Download NLTK's punct tokenizer, which is used for sentence splitting.

2. Robot Detector 

In this section we used  GPT-2 model:

We used perplexity:
perplexity used for  how to predictable the text is.

If it is low perplexity then  higher chance of being ai-generated

if it is high perplexity higher chance of being human writing

Burstiness is used for check sentence variation.

In human text has more variation.

AI text tends to be repetitive.

3. Emotional Thermometer

Sentiment is used for  extracted using the textblob library:

Polarity (-1 to +1)

-1 → Negative

+1 → Positive

Subjectivity (0 to 1)

0 → Objective

1 → Subjective

4. Dataset Handling
Upload CSV file

Its automatic catch text and label columns.

It's help to cleaned the data like null duplicate etc.


5. Metric Calculation

In this section each text calculated:

Perplexity

Burstiness

Polarity

Subjectivity

It's store all of this in a dataframe.

6. Summary Table

The mean and standard deviation are calculated by grouping by.

This provides an overall comparison of human versus AI.

7. T-Test

A statistical test is used to check whether the difference is significant.

If the p-value is low, the difference is considered meaningful.

8. t-SNE Visualization

TF-IDF helps to converts the text to numeric form.

PCA reduces the dimensionality.

t-SNE is used for creates a 2D plot.

It's help to shows that human and AI text fall into different clusters.

9. Output Files

After running the code , the following files are generated:

tsne_visual_proof.png

results_summary.csv

full_metrics.csv

Working of meta_analysis.py

This file is used to generate the forest plot.

Steps:

The CSV file is loaded studies_transparency.csv).

A plot is created with error bars.

A vertical line (x=0) is drawn for reference.

Interpretation:

If the value is on the left side, transparency hurts trust.

If it is on the right side, trust improves.

Final output:

forest_plot.png

How to Run

Install the required libraries:

pip install pandas, numpy, nltk, textblob, transformers, torch, scikit-learn, matplotlib, seaborn, scipy.

Place the dataset in the same folder.

Run:

python analysis.py
python meta_analysis.py
Conclusion

From this project It helps to understand the differences between AI and human text.


