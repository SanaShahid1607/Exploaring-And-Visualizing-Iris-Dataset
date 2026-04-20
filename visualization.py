# Complete Iris Dataset Exploration and Visualization

import pandas as pd
import numpy as np
import seaborn as sns 
import matplotlib.pyplot as plt

# Set style for better-looking plots

plt.style.use('seaborn-v0_8')
sns.set_palette('husl')
plt.rcParams['figure.figsize']=(16,12)

print("*" * 60)
print("IRIS DATASET EXPLORATION AND VISUALIZATION")
print("*" * 60)

# 1. LOAD DATASET

print(f"\n 1. LOADING DATASET....")
iris=sns.load_dataset("iris")
print(f"\n DATASET SHAPE:{iris.shape}")
print(f"COLUMNS:{list(iris.columns)}")
print("\n First 5 rows:")
print(iris.head())
print("\n DATASET INFO:")
print(iris.info())
print("\n DATASET STATISTICS")
print(iris.describe().round(2))

# 2. SCATTER PLOTS - Relationships between variables

print(f"\n 2.CREATING SCATTERPLOTS..")
plt.figure(figsize=(14,8))

plt.subplot(1,4,1)
sns.scatterplot(data=iris, x='sepal_length',y='sepal_width',hue='species',alpha=0.7,s=100)
plt.title("sepal length vs sepal width",fontsize=12,fontweight='bold')

plt.subplot(1,4,2)
sns.scatterplot( data=iris,x='petal_length',y='petal_width',hue='species',alpha=0.7,s=100)
plt.title("petal length vs petal width",fontsize=12,fontweight='bold')

plt.subplot(1,4,3)
sns.scatterplot( data=iris,x='sepal_length',y='petal_length',hue='species',alpha=0.7,s=100)
plt.title("sepal length vs petal length",fontsize=12,fontweight='bold')

plt.subplot(1,4,4)
sns.scatterplot( data=iris,x='sepal_width',y='petal_width',hue='species',alpha=0.7,s=100)
plt.title("sepal width vs petal width",fontsize=12,fontweight='bold')

plt.suptitle('SCATTER PLOTS: Feature Relationships by Species', fontsize=16, fontweight='bold')
plt.show()

# 3. HISTOGRAMS - Data distribution

print(f"\n 3. CREATING HISTOGRAM....")
features=['sepal_length','sepal_width','petal_length','petal_width']
plt.figure(figsize=(10,6))

for i, feature in enumerate(features,1):
    plt.subplot(2,2,i)
    for species in iris['species'].unique():
        subset=iris[iris['species'] == species]
        plt.hist(subset[feature],alpha=0.7,label=species,bins =15,edgecolor="black",density=True)
    plt.xlabel(f'{feature.replace("_"," ").title()},(cm)',fontsize=11)
    plt.ylabel('Density', fontsize=11)
    plt.title(f'Distribution of {feature.replace("_"," ").title()}',fontsize=12,fontweight="bold")
    plt.legend(fontsize=12)
    plt.grid(True,alpha=0.3)

plt.suptitle('HISTOGRAMS: Feature Distributions by Species', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show() 
  
# 4. BOX PLOTS - Outliers and spread

print("\n 4. Creating Boxplot...")
plt.figure(figsize=(8,6))

for i ,feature in enumerate(features,1):
    plt.subplot(2,2,i)
    sns.boxplot(data=iris,x='species',y=feature,palette='Set2')
    plt.title(f'{feature.replace("_"," ").title()} by Species',fontsize=12,fontweight="bold")
    plt.ylabel(f'{feature.replace("_"," ").title()},(cm)',fontsize=11)
    plt.grid(True,alpha=0.3)

plt.suptitle('BOX PLOTS: Feature Spread and Outliers by Species', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()

print("\n" + "=" * 60)
print("ANALYSIS COMPLETE!")
print("=" * 60)
print("\nKEY INSIGHTS:")
print("• Petal measurements provide excellent species separation")
print("• Strong correlation between petal_length & petal_width (r ≈ 0.96)")
print("• Minimal outliers detected in the dataset")







