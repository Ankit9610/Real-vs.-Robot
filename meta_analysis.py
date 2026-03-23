# 1.This line of our code will load the data which we have taken from the selected 10 different studies.
# I have also mentioned the names of all academic papers in the reference section of our paper.
# Three things which it will take from the csv files are :- study name', 'effect_size', and 'std_err'




import pandas as pd
import matplotlib.pyplot as plt

# This will load my csv file in which I have kept data.
studies = pd.read_csv('studies_transparency.csv')

# 2. Here this line of code will create a new figure. The width of the figure is 10 and height is 6 inches.

# 3. This code will generate the Forest Plot. 
# Here we have used  fmt='o'to draw points as a circle.
# We have used xerr=studies['std_err'] to display standard error for each effect size
# We have used capsize=5: to add caps at the ends of error bars so that it is clearly and very good looking visible.
# In the last we used color='blue': make points and lines of blue colour.


plt.figure(figsize=(10, 6))
plt.errorbar(studies['effect_size'], range(len(studies)),
             xerr=studies['std_err'], fmt='o', capsize=5, color='blue')

# 4. Below line of code will help us to draw a dotted line vertically on 0. 
# I have done this to see if the effect is positive or negative.
# This also represents zero or not effect.

# 5. The first two lines of our code below this comment will help to make X-axis and Y-axis of our result image.Effect size is on X-axis.
#Negative effect size here means transparency hurts.    
# Here we have used plt.title to give title to the image which will get created.
# Then the command plt.savefig will save the image in our folder. We have given here 300 dpi for high resolution and have also used bbox_inches='tight' to remove extra whitespace.
#Finally plt.show() command will display a picture on our screen after execution.




plt.axvline(x=0, color='black', linestyle='--')
plt.yticks(range(len(studies)), studies['study'])
plt.xlabel('Effect Size (Negative = Transparency hurts trust)')
plt.title('Forest Plot: Does "Written by AI" Hurt Trust? (Meta-Analysis)')
plt.savefig('forest_plot.png', dpi=300, bbox_inches='tight')
plt.show()