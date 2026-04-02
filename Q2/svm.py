import numpy as np
from PIL import Image
import os
from sklearn.metrics import accuracy_score
import cvxopt
import matplotlib.pyplot as plt
import time
from sklearn.svm import SVC 
from itertools import combinations
import seaborn as sns
import random
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import KFold, cross_val_score

class CustomSVM:
    def __init__(self, kernel='linear', C=1.0, gamma=0.001):
        self.kernel = kernel
        self.C = C
        self.gamma = gamma
        self.w = None
        self.b = None
        self.alphas = None
        self.support_vectors = None
        self.support_vector_labels = None
        self.support_vector_alphas = None
        self.X_train = None
        cvxopt.solvers.options['show_progress'] = False

    def _kernel_function(self, X1, X2):
        if self.kernel == 'linear':
            return X1 @ X2.T
        elif self.kernel == 'rbf':
            sq_dists = -2 * (X1 @ X2.T) + np.sum(X1**2, axis=1)[:, np.newaxis] + np.sum(X2**2, axis=1)
            return np.exp(-self.gamma * sq_dists)
        else:
            raise ValueError(f"Unsupported kernel: {self.kernel}")

    def pre_process_image(self, image_path):
        try:
            img = Image.open(image_path)
            img = img.convert('RGB')
            resized_img = img.resize((32, 32))
            img_array = np.array(resized_img)
            flattened_vector = img_array.flatten()
            normalized_vector = flattened_vector.astype(float) / 255.0
            return normalized_vector
        except Exception:
            return None

    def load_dataset(self, dataset_path):
        features, labels = [], []
        class_names = sorted([d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))])
        print(f"Loading from {os.path.basename(dataset_path)}...")
        for class_label, class_name in enumerate(class_names):
            class_dir = os.path.join(dataset_path, class_name)
            for image_name in os.listdir(class_dir):
                processed_image = self.pre_process_image(os.path.join(class_dir, image_name))
                if processed_image is not None:
                    features.append(processed_image)
                    labels.append(class_label)
        return np.array(features), np.array(labels)

    def train(self, X_train, y_train):
        self.X_train = X_train
        print(f"\nTraining Custom CVXOPT SVM ({self.kernel.upper()} kernel)...")
        y_train_svm = np.where(y_train == 0, -1, 1).astype(float)
        m, n = X_train.shape

        K = self._kernel_function(X_train, X_train)
        P = cvxopt.matrix(np.outer(y_train_svm, y_train_svm) * K)
        q = cvxopt.matrix(-np.ones(m))
        G = cvxopt.matrix(np.vstack((-np.eye(m), np.eye(m))))
        h = cvxopt.matrix(np.hstack((np.zeros(m), np.ones(m) * self.C)))
        A = cvxopt.matrix(y_train_svm, (1, m))
        b = cvxopt.matrix(0.0)

        solution = cvxopt.solvers.qp(P, q, G, h, A, b)
        self.alphas = np.ravel(solution['x'])

        sv_mask = self.alphas > 1e-5
        self.support_vector_alphas = self.alphas[sv_mask]
        self.support_vectors = X_train[sv_mask]
        self.support_vector_labels = y_train_svm[sv_mask]
        
        if self.kernel == 'linear':
            self.w = np.sum(self.support_vector_alphas[:, np.newaxis] * self.support_vector_labels[:, np.newaxis] * self.support_vectors, axis=0)

        margin_sv_indices = np.where((self.alphas > 1e-5) & (self.alphas < self.C - 1e-5))[0]
        if len(margin_sv_indices) > 0:
            k = margin_sv_indices[0]
            K_sv_k = K[sv_mask, k] 
            s = np.sum(self.support_vector_alphas * self.support_vector_labels * K_sv_k)
            self.b = y_train_svm[k] - s
        else:
            self.b = 0
            print("Warning: No CVXOPT support vectors on the margin.")
    
    def decision_function(self, X_data):
        
        if self.kernel == 'linear':
            return np.dot(X_data, self.w) + self.b
        else:
            K_pred = self._kernel_function(X_data, self.support_vectors)
            return np.sum(K_pred * self.support_vector_labels * self.support_vector_alphas, axis=1) + self.b

    def predict(self, X_data):
        decision_values = self.decision_function(X_data)
        predictions_svm = np.sign(decision_values)
        return np.where(predictions_svm == -1, 0, 1)
    
    def visualize_support_vectors(self):
        print("\n(c) Visualizing Top 5 Support Vectors")
        num_to_plot = min(5, len(self.support_vector_alphas))
        if num_to_plot == 0:
            print("No support vectors to plot.")
            return
          
        top_indices = np.argsort(self.support_vector_alphas)[-num_to_plot:]
        top_sv = self.support_vectors[top_indices]
        
        fig, axes = plt.subplots(1, num_to_plot, figsize=(3 * num_to_plot, 3))
        fig.suptitle(f"Top Support Vectors ({self.kernel.upper()} Kernel)")
        axes = np.ravel(axes)
        for i, ax in enumerate(axes):
            ax.imshow(top_sv[i].reshape(32, 32, 3))
            ax.axis('off')
        plt.show()

def run_cvxopt_experiment(kernel_params, train_data, test_data):
    X_train, y_train = train_data
    X_test, y_test = test_data
    
    model = CustomSVM(**kernel_params)
    
    start_time = time.time()
    model.train(X_train, y_train)
    training_time = time.time() - start_time
    
    accuracy = accuracy_score(y_test, model.predict(X_test))
    
    results = {
        'nSV': len(model.support_vectors),
        'SVs': model.support_vectors,
        'w': model.w,
        'b': model.b,
        'accuracy': accuracy,
        'time': training_time,
        'model': model
    }

    return results

def run_sklearn_experiment(kernel_params, train_data, test_data):
    X_train, y_train = train_data
    X_test, y_test = test_data
    
    print(f"\nTraining Scikit-learn SVM ({kernel_params.get('kernel', 'rbf').upper()} kernel)...")
    model = SVC(**kernel_params, probability=False)

    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time
    
    accuracy = model.score(X_test, y_test)
    
    results = {
        'nSV': len(model.support_vectors_),
        'SVs': model.support_vectors_,
        'w': model.coef_.ravel() if kernel_params.get('kernel') == 'linear' else None,
        'b': model.intercept_[0],
        'accuracy': accuracy,
        'time': training_time,
        'model': model
    }

    return results

def q1():
    print(f"(a) Number of support vectors (linear kernel): {cvx_lin['nSV']}")
    print(f"(b) Intercept b (linear kernel): {cvx_lin['b']:.4f}")
    print(f"Weight vector w (linear kernel): Min={cvx_lin['w'].min():.4f}, Max={cvx_lin['w'].max():.4f}, Mean={cvx_lin['w'].mean():.4f}")
    print(f"Test accuracy (linear kernel): {cvx_lin['accuracy'] * 100:.2f}%")
    cvx_lin['model'].visualize_support_vectors()
    
def q2():

    print("\n(a) Support Vector Comparison")
    print(f"Linear Kernel SVs: {cvx_lin['nSV']}")
    print(f"Gaussian Kernel SVs: {cvx_rbf['nSV']}")
    linear_sv_set = {v.tobytes() for v in cvx_lin['SVs']}
    rbf_sv_set = {v.tobytes() for v in cvx_rbf['SVs']}
    matching_sv_count = len(linear_sv_set.intersection(rbf_sv_set))
    print(f"Number of matching SVs: {matching_sv_count}")

    print(f"(b) Intercept b (Gaussian kernel): {cvx_rbf['b']:.4f}")
    print(f"Weight vector w cannot be computed for Gaussian kernel.")
    print(f"Test accuracy (Gaussian kernel): {cvx_rbf['accuracy'] * 100:.2f}%")
    cvx_rbf['model'].visualize_support_vectors()

    print("\n (d) Test Accuracy Comparison")
    print(f"Linear Kernel Accuracy: {cvx_lin['accuracy'] * 100:.2f}%")
    print(f"Gaussian Kernel Accuracy: {cvx_rbf['accuracy'] * 100:.2f}%")
    if cvx_rbf['accuracy'] > cvx_lin['accuracy']:
        print("Conclusion: The Gaussian kernel performed better on this dataset.")
    else:
        print("Conclusion: The Linear kernel performed better on this dataset.")

def q3():
    # (a) Compare Support Vectors
    print("\n(a) Support Vector Comparison")
    print(f"CVXOPT Linear nSV: {cvx_lin['nSV']} | Scikit-learn Linear nSV: {sk_lin['nSV']}")
    print(f"CVXOPT Gaussian nSV: {cvx_rbf['nSV']} | Scikit-learn Gaussian nSV: {sk_rbf['nSV']}")
    
    linear_sv_set1 = {v.tobytes() for v in cvx_lin['SVs']}
    linear_sv_set2 = {v.tobytes() for v in sk_lin['SVs']}
    print(f"Matching SVs (Linear): {len(linear_sv_set1.intersection(linear_sv_set2))}")

    rbf_sv_set1 = {v.tobytes() for v in cvx_rbf['SVs']}
    rbf_sv_set2 = {v.tobytes() for v in sk_rbf['SVs']}
    print(f"Matching SVs (Gaussian): {len(rbf_sv_set1.intersection(rbf_sv_set2))}")
    
    # (b) Compare w and b (Linear Kernel)
    print("\n(b) w and b Comparison (Linear Kernel)")
    print(f"Intercept (b) | CVXOPT: {cvx_lin['b']:.4f}, Scikit-learn: {sk_lin['b']:.4f}")
    w_diff = np.linalg.norm(cvx_lin['w'] - sk_lin['w'])
    print(f"Weight Vector (w) | Euclidean distance between implementations: {w_diff:.4f}")
    if w_diff < 1e-1:
        print("Note: The weight vectors are very similar, as expected.")
    else:
        print("Note: The weight vectors show some divergence, possibly due to solver differences.")

    # (c) Report Test Accuracy
    print("\n(c) Scikit-learn Test Accuracy")
    print(f"Scikit-learn Linear Accuracy: {sk_lin['accuracy'] * 100:.2f}%")
    print(f"Scikit-learn Gaussian Accuracy: {sk_rbf['accuracy'] * 100:.2f}%")

    # (d) Compare Computational Cost (Training Time)
    print("\n(d) Training Time Comparison")
    print(f"Linear | CVXOPT: {cvx_lin['time']:.4f}s, Scikit-learn: {sk_lin['time']:.4f}s")
    print(f"Gaussian | CVXOPT: {cvx_rbf['time']:.4f}s, Scikit-learn: {sk_rbf['time']:.4f}s")
    print("Note: Scikit-learn (LIBSVM) is highly optimized and expected to be significantly faster.")

class OneVsOneSVM:
   
    def __init__(self, C=1.0, gamma=0.001):
        self.C = C
        self.gamma = gamma
        self.classifiers = {}
        self.classes = None

    def train(self, X, y):
        self.classes = np.unique(y)
        num_classes = len(self.classes)
        print(f"\nTraining One-vs-One SVM for {num_classes} classes")

        for class1, class2 in combinations(self.classes, 2):
            print(f"  Training classifier for classes ({class1}, {class2})...")

            pair_mask = np.isin(y, [class1, class2])
            X_pair = X[pair_mask]
            y_pair = y[pair_mask]
            
            y_binary = np.where(y_pair == class1, 0, 1)

            svm = CustomSVM(kernel='rbf', C=self.C, gamma=self.gamma)
            svm.train(X_pair, y_binary)
            
            self.classifiers[(class1, class2)] = svm
        print("One-vs-One training complete.")

    def predict(self, X_test):
        num_samples = X_test.shape[0]
        num_classes = len(self.classes)
        
        votes = np.zeros((num_samples, num_classes))
        scores = np.zeros((num_samples, num_classes))

        print("\nPredicting with One-vs-One SVM")
        for (class1, class2), svm in self.classifiers.items():
            binary_preds = svm.predict(X_test)
            
            preds_original = np.where(binary_preds == 0, class1, class2)
            
            np.add.at(votes, (np.arange(num_samples), preds_original), 1)
            
            decision_vals = svm.decision_function(X_test)
            scores[:, class1] -= decision_vals
            scores[:, class2] += decision_vals

        final_predictions = np.zeros(num_samples, dtype=int)
        for i in range(num_samples):
            max_votes = np.max(votes[i])
            tied_classes = np.where(votes[i] == max_votes)[0]
            
            if len(tied_classes) == 1:
                final_predictions[i] = tied_classes[0]
            else:
                tied_scores = scores[i, tied_classes]
                winner_in_tie_idx = np.argmax(tied_scores)
                final_predictions[i] = tied_classes[winner_in_tie_idx]
                
        return final_predictions


def q5(train_data, test_data):
    X_train, y_train = train_data
    X_test, y_test = test_data
    
    print("\n" + "="*50 + "\nQuestion 5: Custom Multi-Class SVM \n" + "="*50)
    model = OneVsOneSVM(C=1.0, gamma=0.001)
    
    start_time = time.time()
    model.train(X_train, y_train)
    training_time = time.time() - start_time
    
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    
    print(f"\nCustom SVM Test Accuracy: {accuracy*100:.2f}% (Training time: {training_time:.2f}s)")
    return {'accuracy': accuracy, 'time': training_time, 'preds': predictions}

def q6(train_data, test_data, q5_results):
    X_train, y_train = train_data
    X_test, y_test = test_data
    
    print("\n" + "="*50 + "\n Question 6: Scikit-learn Multi-Class SVM \n" + "="*50)
    model = SVC(kernel='rbf', C=1.0, gamma=0.001)
    
    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time
    
    predictions = model.predict(X_test)
    accuracy = model.score(X_test, y_test)
    
    print(f"\nScikit-learn Test Accuracy: {accuracy*100:.2f}% (Training time: {training_time:.4f}s)")
    
    print("\n(b) Comparison with Custom One-vs-One SVM:")
    print(f"Accuracy     | Custom CVXOPT: {q5_results['accuracy']*100:.2f}%  | Scikit-learn: {accuracy*100:.2f}%")
    print(f"Training Time| Custom CVXOPT: {q5_results['time']:.2f}s    | Scikit-learn: {training_time:.4f}s")
    
    return {'accuracy': accuracy, 'time': training_time, 'preds': predictions}

def q7(y_test, results_dict, X_test, class_names):
    print("\n" + "="*50 + "\nQuestion 7: Confusion Matrix Analysis\n" + "="*50)
    for model_name, data in results_dict.items():
        print(f"\nAnalysis for {model_name.title()} SVM")
        cm = confusion_matrix(y_test, data['preds'])
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
        plt.title(f'Confusion Matrix - {model_name.title()} SVM', fontsize=16)
        plt.ylabel('True Label'); plt.xlabel('Predicted Label'); plt.show()
        
        np.fill_diagonal(cm, 0)
        true_idx, pred_idx = np.unravel_index(np.argmax(cm), cm.shape)
        print(f"Most frequent misclassification: '{class_names[true_idx]}' misclassified as '{class_names[pred_idx]}'.")
        print("This makes sense, as visually similar classes (e.g., cat/dog, automobile/truck) are often confused.")

    sk_preds = results_dict['sklearn']['preds']
    misclassified_indices = np.where(y_test != sk_preds)[0]
    random_indices = random.sample(list(misclassified_indices), min(10, len(misclassified_indices)))
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    fig.suptitle('Examples of Misclassified Images (Scikit-learn)', fontsize=16)
    for i, idx in enumerate(random_indices):
        ax = axes.flat[i]
        ax.imshow(X_test[idx].reshape(32, 32, 3))
        ax.set_title(f"True: {class_names[y_test[idx]]}\nPred: {class_names[sk_preds[idx]]}")
        ax.axis('off')
    plt.tight_layout(rect=[0, 0, 1, 0.96]); plt.show()

def q8(train_data, test_data, base_accuracy):
    X_train, y_train = train_data
    X_test, y_test = test_data
    print("\n" + "="*50 + "\nQuestion 8: 5-Fold Cross-Validation for C\n" + "="*50)
    
    C_values = [1e-5, 1e-3, 1, 5, 10]
    cv_accuracies, test_accuracies = [], []
    
    print("\n(a) Computing 5-fold CV and Test Accuracies.")
    for C in C_values:
        model = SVC(kernel='rbf', gamma=0.001, C=C)
        cv_score = np.mean(cross_val_score(model, X_train, y_train, cv=5))
        cv_accuracies.append(cv_score)
        model.fit(X_train, y_train)
        test_score = model.score(X_test, y_test)
        test_accuracies.append(test_score)
        print(f"  C = {C:<6}: 5-Fold CV Accuracy = {cv_score*100:.2f}%, Test Accuracy = {test_score*100:.2f}%")
        
    print("\n(b) Plotting Accuracies vs. C")
    plt.figure(figsize=(10, 6))
    plt.plot(C_values, cv_accuracies, 'o-', label='5-Fold Cross-Validation Accuracy')
    plt.plot(C_values, test_accuracies, 's--', label='Test Set Accuracy')
    plt.xscale('log'); plt.xlabel('Value of C (log scale)'); plt.ylabel('Accuracy')
    plt.title('SVM Accuracy vs. Regularization Parameter C'); plt.legend(); plt.grid(True, which="both", ls="--")
    plt.show()
    
    best_C_index = np.argmax(cv_accuracies)
    best_C = C_values[best_C_index]
    print(f"The best 5-fold cross-validation accuracy is achieved at C = {best_C}.")
    
    print("\n(c) Training final model with the best C...")
    final_model = SVC(kernel='rbf', gamma=0.001, C=best_C)
    final_model.fit(X_train, y_train)
    final_accuracy = final_model.score(X_test, y_test)
    print(f"Final model accuracy with C={best_C}: {final_accuracy*100:.2f}%")
    
    if final_accuracy > base_accuracy:
        print(f"This is an improvement of {(final_accuracy - base_accuracy)*100:.2f}% over the previous model (C=1.0).")
    else:
        print("This did not improve accuracy over the previous model (C=1.0).")

if __name__ == '__main__':
    TRAIN_DATASET_PATH = "train"
    TEST_DATASET_PATH = "test"

    D = 57  
    if not os.path.isdir(TRAIN_DATASET_PATH) or not os.path.isdir(TEST_DATASET_PATH):
        print("Error: Please set valid paths for the dataset directories.")
    else:
        all_class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
        class_idx_1, class_idx_2 = D % 10, (D + 1) % 10
        
        print("Preparing Data")
        temp_loader = CustomSVM()
        X_train_full, y_train_full = temp_loader.load_dataset(TRAIN_DATASET_PATH)
        train_mask = np.isin(y_train_full, [class_idx_1, class_idx_2])
        X_train, y_train = X_train_full[train_mask], np.where(y_train_full[train_mask] == class_idx_1, 0, 1)

        X_test_full, y_test_full = temp_loader.load_dataset(TEST_DATASET_PATH)
        test_mask = np.isin(y_test_full, [class_idx_1, class_idx_2])
        X_test, y_test = X_test_full[test_mask], np.where(y_test_full[test_mask] == class_idx_1, 0, 1)
        
        full_train_data = (X_train_full, y_train_full)
        full_test_data = (X_test_full, y_test_full)

        cvx_lin = run_cvxopt_experiment({'kernel': 'linear', 'C': 1.0}, (X_train, y_train), (X_test, y_test))
        cvx_rbf = run_cvxopt_experiment({'kernel': 'rbf', 'C': 1.0, 'gamma': 0.001}, (X_train, y_train), (X_test, y_test))
        sk_lin = run_sklearn_experiment({'kernel': 'linear', 'C': 1.0}, (X_train, y_train), (X_test, y_test))
        sk_rbf = run_sklearn_experiment({'kernel': 'rbf', 'C': 1.0, 'gamma': 0.001}, (X_train, y_train), (X_test, y_test))

        q1()
        q2()
        q3()
        q5_results = q5((X_train_full, y_train_full), (X_test_full, y_test_full))
        q6_results = q6((X_train_full, y_train_full), (X_test_full, y_test_full), q5_results)
        results_for_q7 = {'custom': q5_results, 'sklearn': q6_results}
        q7(y_test_full, results_for_q7, X_test_full, all_class_names)
        base_sk_accuracy = q6_results['accuracy']
        q8((X_train_full, y_train_full), (X_test_full, y_test_full), base_sk_accuracy)