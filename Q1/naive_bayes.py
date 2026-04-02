import numpy as np
import pandas as pd
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.util import ngrams

class NaiveBayes:
    def __init__(self):
        pass
        
    def fit(self, df, smoothening, class_col="Class Index", text_col="Tokenized Description"):
        labels_temp = df[class_col].to_numpy()
        texts_temp = df[text_col].to_numpy()

        self.labels = np.unique(labels_temp)
        texts = np.array([np.array(text.split()) for text in texts_temp], dtype=object)
        self.vocabulary = np.unique(np.concatenate(texts))

        n = len(texts)
        k = len(self.labels)
        m = len(self.vocabulary)

        self.indices = {word: index for index, word in enumerate(self.vocabulary)}

        labels_counts = df[class_col].value_counts().sort_index().to_numpy()
        self.phi = (labels_counts + smoothening) / (n + k * smoothening)

        word_counts_per_labels = np.zeros((m, k))
        for i in range(n):
            label_index = np.where(self.labels == labels_temp[i])[0][0]
            for word in texts[i]:
                if word in self.indices:
                    word_index = self.indices[word]
                    word_counts_per_labels[word_index, label_index] += 1
        
        numerator = word_counts_per_labels + smoothening
        denominator = np.sum(word_counts_per_labels, axis=0) + (m * smoothening)
        self.not_found = smoothening / denominator
        self.word_counts_per_class = word_counts_per_labels

        self.PHI = numerator / denominator
    
    def predict(self, df, text_col="Tokenized Description", predicted_col="Predicted"):
        texts_temp = df[text_col].to_numpy()
        texts = np.array([np.array(text.split()) for text in texts_temp], dtype=object)

        predictions = []
        for text in texts:
            log_posterior = np.log(self.phi).copy()
            
            for word in text:
                if word in self.indices:
                    word_index = self.indices[word]
                    log_posterior += np.log(self.PHI[word_index, :])
                else:
                    log_posterior += np.log(self.not_found)
                    
            
            predicted_class_index = np.argmax(log_posterior)
            predictions.append(self.labels[predicted_class_index])
        
        df[predicted_col] = predictions
        return df
    
    @staticmethod
    def predict2(df, naive_bayes_title, naive_bayes_content, text_col1="title", text_col2="content", predicted_col="Predicted"):
        if not np.array_equal(naive_bayes_title.labels, naive_bayes_content.labels):
            raise ValueError("Models for title and content must have the same class labels and order.")

        texts1 = df[text_col1].astype(str).to_numpy()
        texts2 = df[text_col2].astype(str).to_numpy()

        predictions = []
        for i in range(len(texts1)):
            log_posterior = np.log(naive_bayes_title.phi).copy()

            for word in texts1[i].split():
                if word in naive_bayes_title.indices:
                    word_index = naive_bayes_title.indices[word]
                    log_posterior += np.log(naive_bayes_title.PHI[word_index, :])
                else:
                    log_posterior += np.log(naive_bayes_title.not_found)

            for word in texts2[i].split():
                if word in naive_bayes_content.indices:
                    word_index = naive_bayes_content.indices[word]
                    log_posterior += np.log(naive_bayes_content.PHI[word_index, :])
                else:
                    log_posterior += np.log(naive_bayes_content.not_found)
                 
            predicted_class_index = np.argmax(log_posterior)
            predictions.append(naive_bayes_title.labels[predicted_class_index])
        
        df_copy = df.copy()
        df_copy[predicted_col] = predictions
        return df_copy
    
    def plot_word_clouds(self):
        if not hasattr(self, 'word_counts_per_class'):
            return

        all_my_class_labels = self.labels
        number_of_classes = len(all_my_class_labels)

        figure, plots = plt.subplots(1, number_of_classes, figsize=(number_of_classes * 6, 6))

        if number_of_classes == 1:
            plots = [plots]

        for index, current_label in enumerate(all_my_class_labels):
            
            counts_for_this_class = self.word_counts_per_class[:, index]
            
            word_and_count_dictionary = {}
            for word, count in zip(self.vocabulary, counts_for_this_class):
                if count > 0:
                    word_and_count_dictionary[word] = count

            if not word_and_count_dictionary:
                print(f"I couldn't find any words for the '{current_label}' class, so I'm skipping its word cloud.")
                continue

            word_cloud_image = WordCloud(
                width=800, 
                height=600, 
                background_color='white'
            ).generate_from_frequencies(word_and_count_dictionary)
            
            plot_for_this_class = plots[index]
            
            plot_for_this_class.imshow(word_cloud_image, interpolation='bilinear')
            plot_for_this_class.set_title(f"{current_label} Class")
            plot_for_this_class.axis('off')

        plt.tight_layout(pad=2)
        plt.show()

    def stemming_and_removing_stop_words(self,text):

        text = str(text).lower()
        text = re.sub(r'[^a-z\s]', '', text)
        tokens = nltk.word_tokenize(text)
        stop_words = set(stopwords.words('english'))
        words_without_stopwords = [word for word in tokens if word not in stop_words]
        stemmer = PorterStemmer()
        stemmed_words = [stemmer.stem(word) for word in words_without_stopwords]

        return " ".join(stemmed_words)
    def unigrams_and_bigrams(self, text):

        text = str(text).lower()
        text = re.sub(r'[^a-z\s]', '', text)
        unigrams = nltk.word_tokenize(text)
        bigram_tuples = list(ngrams(unigrams, 2))
        bigrams = ["_".join(bigram) for bigram in bigram_tuples]
        all_features = unigrams + bigrams
        
        return " ".join(all_features)
    def preprocess_trigrams(self, text):
        text = str(text).lower()
        text = re.sub(r'[^a-z\s]', '', text)
        raw_unigrams = nltk.word_tokenize(text)
        bigrams = ["_".join(gram) for gram in ngrams(raw_unigrams, 2)]
        trigrams = ["_".join(gram) for gram in ngrams(raw_unigrams, 3)]
        all_features = raw_unigrams + bigrams + trigrams
        return " ".join(all_features)
    
    def pre_processing(self,text):

        text = str(text).lower()
        text = re.sub(r'[^a-z\s]', '', text)
        tokens = nltk.word_tokenize(text)
        stop_words = set(stopwords.words('english'))
        words_without_stopwords = [word for word in tokens if word not in stop_words]
        stemmer = PorterStemmer()
        unigrams = [stemmer.stem(word) for word in words_without_stopwords]
        bigram_tuples = list(ngrams(unigrams, 2))
        bigrams = ["_".join(bigram) for bigram in bigram_tuples]
        all_features = unigrams + bigrams

        return  " ".join(all_features)
    def combine_text(self, df, text_col1, text_col2, final_text):

        df[final_text] = df[text_col1] + " " + df[text_col2]
        return df
    
    def confusion_matrix(self, df, predicted_col, label_col):

        labels_temp = df[label_col].to_numpy()
        predicted_labels = df[predicted_col].to_numpy()
        labels = np.unique(np.concatenate((self.labels, labels_temp)))
        num_labels = len(labels)
        indicies = {label: i for i, label in enumerate(labels)}

        conf_matrix = np.zeros((num_labels, num_labels), dtype=int)
        for actual, predicted in zip(labels_temp, predicted_labels):
            actual_idx = indicies[actual]
            predicted_idx = indicies[predicted]
            conf_matrix[actual_idx, predicted_idx] += 1

        print(" " * 12 + " ".join([f"{'Predicted' + str(label):<8}" for label in labels]))
        for i, label in enumerate(labels):
            print(f"Actual {label:<5} |", " ".join([f"{conf_matrix[i, j]:<8}" for j in range(num_labels)]))

    def accuracy(self, df, predicted_col, label_col):
        
        actual_labels = df[label_col].to_numpy()
        predicted_labels = df[predicted_col].to_numpy()
        
        labels = np.unique(np.concatenate((self.labels, actual_labels)))
        num_labels = len(labels)
        indices = {label: i for i, label in enumerate(labels)}

        conf_matrix = np.zeros((num_labels, num_labels), dtype=int)
        for actual, predicted in zip(actual_labels, predicted_labels):
            if actual in indices and predicted in indices:
                actual_idx = indices[actual]
                predicted_idx = indices[predicted]
                conf_matrix[actual_idx, predicted_idx] += 1

        # print("\nConfusion Matrix:")
        # print(" " * 12 + " ".join([f"{'Pred ' + str(label):<8}" for label in labels]))
        # for i, label in enumerate(labels):
        #     print(f"Actual {label:<5} |", " ".join([f"{conf_matrix[i, j]:<8}" for j in range(num_labels)]))

        per_class_precision, per_class_recall, per_class_f1, supports = [], [], [], []

        for i in range(num_labels):
            tp = conf_matrix[i, i]
            fp = np.sum(conf_matrix[:, i]) - tp
            fn = np.sum(conf_matrix[i, :]) - tp
            supports.append(tp + fn)

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            per_class_precision.append(precision)
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            per_class_recall.append(recall)
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            per_class_f1.append(f1)
        
        total_samples = np.sum(supports)
        
        # print("\nPer-Class Metrics:")
        # print(f"{'Class':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'Support':<10}")
        # print("-" * 65)
        # for i, label in enumerate(labels):
        #     print(f"{label:<10} | {per_class_precision[i]:<10.2f} | {per_class_recall[i]:<10.2f} | {per_class_f1[i]:<10.2f} | {supports[i]:<10}")
        
        macro_precision = np.mean(per_class_precision)
        macro_recall = np.mean(per_class_recall)
        macro_f1 = np.mean(per_class_f1)
        
        weighted_precision = np.sum(np.array(per_class_precision) * supports) / total_samples
        weighted_recall = np.sum(np.array(per_class_recall) * supports) / total_samples
        weighted_f1 = np.sum(np.array(per_class_f1) * supports) / total_samples
        
        micro_avg = np.sum(np.diag(conf_matrix)) / total_samples

        print(f"{'Average':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10}")
        print("-" * 45)
        print(f"{'Micro':<10} | {micro_avg:<10.2f} | {micro_avg:<10.2f} | {micro_avg:<10.2f}")
        print(f"{'Macro':<10} | {macro_precision:<10.2f} | {macro_recall:<10.2f} | {macro_f1:<10.2f}")
        print(f"{'Weighted':<10} | {weighted_precision:<10.2f} | {weighted_recall:<10.2f} | {weighted_f1:<10.2f}")
        print("-" * 65)

def q1(TEXT_COL = 'content', accuracy_report=False):
    CLASS_COL = 'label'
    PREDICTED_COL = 'predicted_label'

    train_df = pd.read_csv("train.csv")
    test_df = pd.read_csv("test.csv")
    print("Successfully loaded train.csv and test.csv.")

    naive_bayes = NaiveBayes()
    smoothening = 1
    naive_bayes.fit(train_df, smoothening, class_col=CLASS_COL, text_col=TEXT_COL)
    print("Model training complete.")

    train_predictions_df = naive_bayes.predict(train_df, text_col=TEXT_COL, predicted_col=PREDICTED_COL)
    test_predictions_df = naive_bayes.predict(test_df, text_col=TEXT_COL, predicted_col=PREDICTED_COL)
    print("Predictions made on both train and test sets.")
    if not accuracy_report:
        # Training Accuracy
        train_correct = (train_predictions_df[CLASS_COL] == train_predictions_df[PREDICTED_COL]).sum()
        train_total = len(train_predictions_df)
        train_accuracy = train_correct / train_total
        
        # Testing Accuracy
        test_correct = (test_predictions_df[CLASS_COL] == test_predictions_df[PREDICTED_COL]).sum()
        test_total = len(test_predictions_df)
        test_accuracy = test_correct / test_total

        print(f"Training Accuracy: {train_correct}/{train_total} = {train_accuracy:.2%}")
        print(f"Testing Accuracy:  {test_correct}/{test_total} = {test_accuracy:.2%}")

        #Plotting the Word Cloud
        naive_bayes.plot_word_clouds()
    else:
        # naive_bayes.accuracy(train_predictions_df, PREDICTED_COL, CLASS_COL)
        naive_bayes.accuracy(test_predictions_df, PREDICTED_COL, CLASS_COL)

def q2(TEXT_COL = 'content', accuracy_report = False):

    CLASS_COL = 'label'
    PREDICTED_COL = 'predicted_label'
    TEXT_COL2 = 'transformed_text'

    train_df = pd.read_csv("train.csv")
    test_df = pd.read_csv("test.csv")
    print("Successfully loaded train.csv and test.csv.")

    naive_bayes = NaiveBayes()
    transformed_train_df = train_df.copy()
    transformed_test_df = test_df.copy()

    print(f"Cleaning and transforming the '{TEXT_COL}' column.")
    transformed_train_df[TEXT_COL2] = transformed_train_df[TEXT_COL].apply(naive_bayes.stemming_and_removing_stop_words)
    transformed_test_df[TEXT_COL2] = transformed_test_df[TEXT_COL].apply(naive_bayes.stemming_and_removing_stop_words)
    print("Transformation complete.")

    smoothening = 1
    naive_bayes.fit(transformed_train_df, smoothening, class_col=CLASS_COL, text_col=TEXT_COL2)
    print("Model training complete.")

    train_predictions_df = naive_bayes.predict(transformed_train_df, text_col=TEXT_COL2, predicted_col=PREDICTED_COL)
    test_predictions_df = naive_bayes.predict(transformed_test_df, text_col=TEXT_COL2, predicted_col=PREDICTED_COL)
    print("Predictions made on both train and test sets.")
    if not accuracy_report:
        # Training Accuracy
        train_correct = (train_predictions_df[CLASS_COL] == train_predictions_df[PREDICTED_COL]).sum()
        train_total = len(train_predictions_df)
        train_accuracy = train_correct / train_total
        
        # Testing Accuracy
        test_correct = (test_predictions_df[CLASS_COL] == test_predictions_df[PREDICTED_COL]).sum()
        test_total = len(test_predictions_df)
        test_accuracy = test_correct / test_total

        print(f"Training Accuracy after Stemming and removing Stop Words: {train_correct}/{train_total} = {train_accuracy:.2%}")
        print(f"Testing Accuracy after Stemming and removing Stop Words:  {test_correct}/{test_total} = {test_accuracy:.2%}")

        naive_bayes.plot_word_clouds()
    else:
        # naive_bayes.accuracy(train_predictions_df, PREDICTED_COL, CLASS_COL)
        naive_bayes.accuracy(test_predictions_df, PREDICTED_COL, CLASS_COL)

def q3(TEXT_COL = 'content', accuracy_report=False):

    CLASS_COL = 'label'
    PREDICTED_COL = 'predicted_label'

    train_df = pd.read_csv("train.csv")
    test_df = pd.read_csv("test.csv")
    print("Successfully loaded train.csv and test.csv.")

    naive_bayes = NaiveBayes()
    transformed_train_df = train_df.copy()
    transformed_test_df = test_df.copy()

    print(f"Cleaning and transforming the '{TEXT_COL}' column.")
    transformed_train_df['transformed_text'] = transformed_train_df[TEXT_COL].apply(naive_bayes.pre_processing)
    transformed_test_df['transformed_text'] = transformed_test_df[TEXT_COL].apply(naive_bayes.pre_processing)
    TEXT_COL = 'transformed_text'
    print("Transformation complete.")

    smoothening = 1
    naive_bayes.fit(transformed_train_df, smoothening, class_col=CLASS_COL, text_col=TEXT_COL)
    print("Model training complete.")

    train_predictions_df = naive_bayes.predict(transformed_train_df, text_col=TEXT_COL, predicted_col=PREDICTED_COL)
    test_predictions_df = naive_bayes.predict(transformed_test_df, text_col=TEXT_COL, predicted_col=PREDICTED_COL)
    print("Predictions made on both train and test sets.")
    
    if not accuracy_report:
        # Training Accuracy
        train_correct = (train_predictions_df[CLASS_COL] == train_predictions_df[PREDICTED_COL]).sum()
        train_total = len(train_predictions_df)
        train_accuracy = train_correct / train_total
        
        # Testing Accuracy
        test_correct = (test_predictions_df[CLASS_COL] == test_predictions_df[PREDICTED_COL]).sum()
        test_total = len(test_predictions_df)
        test_accuracy = test_correct / test_total

        print(f"Training Accuracy after Stemming and removing Stop Words and Biagrams: {train_correct}/{train_total} = {train_accuracy:.2%}")
        print(f"Testing Accuracy after Stemming and removing Stop Words and Biagrams:  {test_correct}/{test_total} = {test_accuracy:.2%}")

        naive_bayes.plot_word_clouds()

    else:
        # naive_bayes.accuracy(train_predictions_df, PREDICTED_COL, CLASS_COL)
        naive_bayes.accuracy(test_predictions_df, PREDICTED_COL, CLASS_COL)
    
    CLASS_COL = 'label'
    PREDICTED_COL = 'predicted_label'
    TEXT_COL='content'

    train_df = pd.read_csv("train.csv")
    test_df = pd.read_csv("test.csv")
    print("Successfully loaded train.csv and test.csv.")

    naive_bayes = NaiveBayes()
    transformed_train_df = train_df.copy()
    transformed_test_df = test_df.copy()

    transformed_train_df['transformed_text'] = transformed_train_df[TEXT_COL].apply(naive_bayes.unigrams_and_bigrams)
    transformed_test_df['transformed_text'] = transformed_test_df[TEXT_COL].apply(naive_bayes.unigrams_and_bigrams)
    TEXT_COL = 'transformed_text'
    print("Transformation complete.")

    smoothening = 1
    naive_bayes.fit(transformed_train_df, smoothening, class_col=CLASS_COL, text_col=TEXT_COL)
    print("Model training complete.")

    train_predictions_df = naive_bayes.predict(transformed_train_df, text_col=TEXT_COL, predicted_col=PREDICTED_COL)
    test_predictions_df = naive_bayes.predict(transformed_test_df, text_col=TEXT_COL, predicted_col=PREDICTED_COL)
    print("Predictions made on both train and test sets.")
    
    if not accuracy_report:
        # Training Accuracy
        train_correct = (train_predictions_df[CLASS_COL] == train_predictions_df[PREDICTED_COL]).sum()
        train_total = len(train_predictions_df)
        train_accuracy = train_correct / train_total
        
        # Testing Accuracy
        test_correct = (test_predictions_df[CLASS_COL] == test_predictions_df[PREDICTED_COL]).sum()
        test_total = len(test_predictions_df)
        test_accuracy = test_correct / test_total

        print(f"Training Accuracy after Unigrams and Bigrams only: {train_correct}/{train_total} = {train_accuracy:.2%}")
        print(f"Testing Accuracy after Unigrams and Bigrams only:  {test_correct}/{test_total} = {test_accuracy:.2%}")

        naive_bayes.plot_word_clouds()

    else:
        # naive_bayes.accuracy(train_predictions_df, PREDICTED_COL, CLASS_COL)
        naive_bayes.accuracy(test_predictions_df, PREDICTED_COL, CLASS_COL)

def q4():
    q1(accuracy_report=True)
    q2(accuracy_report=True)
    q3(accuracy_report=True)

def q5(accuracy_report=False):

    TEXT_COL='title'
    q1(TEXT_COL,accuracy_report)
    q2(TEXT_COL,accuracy_report)
    q3(TEXT_COL,accuracy_report)

def q6(accuracy_report=False):
    CLASS_COL = 'label'
    TEXT_COL_CONTENT = 'content'
    TEXT_COL_TITLE = 'title'
    TEXT_COL_COMBINED = 'full_text'
    PREDICTED_COL = 'predicted_label'
    smoothening = 1

    try:
        train_df = pd.read_csv("train.csv")
        test_df = pd.read_csv("test.csv")
        print("Successfully loaded train.csv and test.csv.")
    except FileNotFoundError:
        print("Error: Could not find 'train.csv' or 'test.csv'.")
        return

    nb_concatenated = NaiveBayes()
    
    train_df_a = nb_concatenated.combine_text(train_df, TEXT_COL_CONTENT, TEXT_COL_TITLE, TEXT_COL_COMBINED)
    test_df_a = nb_concatenated.combine_text(test_df, TEXT_COL_CONTENT, TEXT_COL_TITLE, TEXT_COL_COMBINED)
    
    nb_concatenated.fit(train_df_a, smoothening, class_col=CLASS_COL, text_col=TEXT_COL_COMBINED)
    print("Model for concatenated text trained.")

    test_predictions_a = nb_concatenated.predict(test_df_a, text_col=TEXT_COL_COMBINED, predicted_col=PREDICTED_COL)
    
    if accuracy_report:
        nb_concatenated.accuracy(test_predictions_a, PREDICTED_COL, CLASS_COL)
    else:
        test_correct_a = (test_predictions_a[CLASS_COL] == test_predictions_a[PREDICTED_COL]).sum()
        test_total_a = len(test_predictions_a)
        test_accuracy_a = test_correct_a / test_total_a
        print(f"Testing Accuracy (Concatenated): {test_correct_a}/{test_total_a} = {test_accuracy_a:.2%}")

    nb_content = NaiveBayes()
    nb_title = NaiveBayes()
    
    nb_content.fit(train_df, smoothening, class_col=CLASS_COL, text_col=TEXT_COL_CONTENT)
    nb_title.fit(train_df, smoothening, class_col=CLASS_COL, text_col=TEXT_COL_TITLE)
    print("Separate models for title and content trained.")

    test_predictions_b = NaiveBayes.predict2(
        test_df, 
        naive_bayes_title=nb_title, 
        naive_bayes_content=nb_content, 
        predicted_col=PREDICTED_COL
    )
    if accuracy_report:
        nb_content.accuracy(test_predictions_b, PREDICTED_COL, CLASS_COL)
    else:
        test_correct_b = (test_predictions_b[CLASS_COL] == test_predictions_b[PREDICTED_COL]).sum()
        test_total_b = len(test_predictions_b)
        test_accuracy_b = test_correct_b / test_total_b
        print(f"Testing Accuracy (Separate Models): {test_correct_b}/{test_total_b} = {test_accuracy_b:.2%}")
    

def q8(TEXT_COL='content'):
    CLASS_COL = 'label'
    PREDICTED_COL = 'predicted_label'

    train_df = pd.read_csv("train.csv")
    test_df = pd.read_csv("test.csv")
    print("Successfully loaded train.csv and test.csv.")

    naive_bayes = NaiveBayes()
    smoothening = 1
    naive_bayes.fit(train_df, smoothening, class_col=CLASS_COL, text_col=TEXT_COL)
    print("Model training complete.")

    train_predictions_df = naive_bayes.predict(train_df, text_col=TEXT_COL, predicted_col=PREDICTED_COL)
    test_predictions_df = naive_bayes.predict(test_df, text_col=TEXT_COL, predicted_col=PREDICTED_COL)
    naive_bayes.confusion_matrix(train_df,PREDICTED_COL,CLASS_COL)
    naive_bayes.confusion_matrix(test_predictions_df,PREDICTED_COL,CLASS_COL)

    print("Predictions made on both train and test sets.")

def q9(TEXT_COL="content",accuracy_report=False):
    CLASS_COL = 'label'
    PREDICTED_COL = 'predicted_label'

    train_df = pd.read_csv("train.csv")
    test_df = pd.read_csv("test.csv")
    print("Successfully loaded train.csv and test.csv.")

    naive_bayes = NaiveBayes()
    transformed_train_df = train_df.copy()
    transformed_test_df = test_df.copy()

    print(f"Cleaning and transforming the '{TEXT_COL}' column.")
    transformed_train_df['transformed_text'] = transformed_train_df[TEXT_COL].apply(naive_bayes.preprocess_trigrams)
    transformed_test_df['transformed_text'] = transformed_test_df[TEXT_COL].apply(naive_bayes.preprocess_trigrams)
    TEXT_COL = 'transformed_text'
    print("Transformation complete.")

    smoothening = 1
    naive_bayes.fit(transformed_train_df, smoothening, class_col=CLASS_COL, text_col=TEXT_COL)
    print("Model training complete.")

    train_predictions_df = naive_bayes.predict(transformed_train_df, text_col=TEXT_COL, predicted_col=PREDICTED_COL)
    test_predictions_df = naive_bayes.predict(transformed_test_df, text_col=TEXT_COL, predicted_col=PREDICTED_COL)
    print("Predictions made on both train and test sets.")
    
    if not accuracy_report:
        # Training Accuracy
        train_correct = (train_predictions_df[CLASS_COL] == train_predictions_df[PREDICTED_COL]).sum()
        train_total = len(train_predictions_df)
        train_accuracy = train_correct / train_total
        
        # Testing Accuracy
        test_correct = (test_predictions_df[CLASS_COL] == test_predictions_df[PREDICTED_COL]).sum()
        test_total = len(test_predictions_df)
        test_accuracy = test_correct / test_total

        print(f"Training Accuracy after Trigrams and Biagrams: {train_correct}/{train_total} = {train_accuracy:.2%}")
        print(f"Testing Accuracy after  Trigrams and Biagrams:  {test_correct}/{test_total} = {test_accuracy:.2%}")

        naive_bayes.plot_word_clouds()

    else:
        # naive_bayes.accuracy(train_predictions_df, PREDICTED_COL, CLASS_COL)
        naive_bayes.accuracy(test_predictions_df, PREDICTED_COL, CLASS_COL)


if __name__ == "__main__":

    # q1()
    # q2()
    # q3()
    # q4()
    # q5()
    # q6()
    q8()
    # q9()
    pass
