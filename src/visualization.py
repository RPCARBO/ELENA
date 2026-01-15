import matplotlib.pyplot as plt
import seaborn as sns

def visualize_emotion_distribution(data):
    plt.figure(figsize=(12,6))
    ax = sns.countplot(x='emotion', data=data)
    plt.title('Emotion Distribution in Dataset')
    plt.xlabel('Emotion Categories')
    plt.ylabel('Count')

    for p in ax.patches:
        ax.annotate(f'{p.get_height():,}', 
                    (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='center', 
                    xytext=(0, 5), 
                    textcoords='offset points')

    plt.tight_layout()
    plt.savefig('emotion_distribution.png')
    plt.close()

def visualize_sentence_lengths(data):
    data['sentence_length'] = data['sentence'].apply(lambda x: len(x.split()))

    plt.figure(figsize=(12,6))
    sns.boxplot(x='emotion', y='sentence_length', data=data)
    plt.title('Sentence Length Distribution by Emotion')
    plt.xlabel('Emotion')
    plt.ylabel('Number of Words')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('sentence_lengths.png')
    plt.close()
