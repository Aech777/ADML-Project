import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree
from sklearn.metrics import accuracy_score, mean_squared_error, mean_absolute_error, classification_report

# Page configuration
st.set_page_config(page_title="Decision Trees Analyzer", layout="wide")

# Title
st.title("🌳 Decision Trees Predictive Analysis")
st.markdown(
    "Interactive tool for understanding and building Decision Tree models")

# Sidebar navigation
page = st.sidebar.radio("Select Option:",
                        ["📚 Introduction", "🎯 Classification", "📈 Regression", "🔧 Pruning Comparison"])

# ==================== INTRODUCTION ====================
if page == "📚 Introduction":
    st.header("Introduction to Decision Trees")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("What is a Decision Tree?")
        st.write("""
        A Decision Tree is a supervised ML algorithm that:
        - Recursively splits data based on feature values
        - Creates a tree-like structure with decision nodes
        - Used for both classification and regression
        
        **Structure:**
        - 🔹 Internal nodes → feature tests
        - 🔹 Branches → outcomes
        - 🔹 Leaf nodes → predictions
        """)

    with col2:
        st.subheader("Advantages & Disadvantages")
        st.write("""
        ✅ **Advantages:**
        - Easy to understand and interpret
        - Minimal data preprocessing
        - Handles numerical & categorical data
        - Provides feature importance
        
        ⚠️ **Disadvantages:**
        - Prone to overfitting
        - Unstable with data changes
        - Can be biased with imbalanced data
        """)

    st.subheader("Splitting Criteria")
    tab1, tab2 = st.tabs(["Entropy", "Gini Index"])

    with tab1:
        st.latex(r"H(S) = -\sum_{i=1}^{c} p_i \log_2(p_i)")
        st.write("- Measures impurity/randomness in data")
        st.write("- Lower entropy → better split")
        st.write("- Used with Information Gain")

    with tab2:
        st.latex(r"Gini(S) = 1 - \sum_{i=1}^{c} p_i^2")
        st.write("- Measures probability of misclassification")
        st.write("- Lower Gini → better split")
        st.write("- Faster to compute than entropy")

# ==================== CLASSIFICATION ====================
elif page == "🎯 Classification":
    st.header("Classification with Iris Dataset")

    # Load data
    iris = load_iris()
    X = iris.data
    y = iris.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    # Sidebar controls
    st.sidebar.subheader("Model Parameters")
    criterion = st.sidebar.radio("Split Criterion:", ["entropy", "gini"])
    max_depth = st.sidebar.slider("Max Depth:", 1, 15, 5)
    min_samples = st.sidebar.slider("Min Samples Split:", 2, 20, 2)

    # Train model
    clf = DecisionTreeClassifier(
        criterion=criterion,
        max_depth=max_depth,
        min_samples_split=min_samples,
        random_state=42
    )
    clf.fit(X_train, y_train)

    # Predictions
    y_pred_train = clf.predict(X_train)
    y_pred_test = clf.predict(X_test)

    train_acc = accuracy_score(y_train, y_pred_train)
    test_acc = accuracy_score(y_test, y_pred_test)

    # Display metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Training Accuracy", f"{train_acc:.4f}")
    with col2:
        st.metric("Testing Accuracy", f"{test_acc:.4f}")
    with col3:
        st.metric("Tree Depth", clf.get_depth())
    with col4:
        st.metric("Leaf Nodes", clf.get_n_leaves())

    # Visualize tree
    st.subheader("Decision Tree Visualization")
    fig, ax = plt.subplots(figsize=(20, 10))
    plot_tree(clf, feature_names=iris.feature_names, class_names=iris.target_names,
              filled=True, ax=ax)
    st.pyplot(fig)

    # Classification report
    st.subheader("Classification Report")
    report = classification_report(
        y_test, y_pred_test, target_names=iris.target_names)
    st.text(report)

    # Feature importance
    st.subheader("Feature Importance")
    importance_df = pd.DataFrame({
        'Feature': iris.feature_names,
        'Importance': clf.feature_importances_
    }).sort_values('Importance', ascending=False)

    fig, ax = plt.subplots()
    ax.barh(importance_df['Feature'], importance_df['Importance'])
    st.pyplot(fig)

# ==================== REGRESSION ====================
elif page == "📈 Regression":
    st.header("Regression with California Housing Dataset")

    # Load data
    housing = fetch_california_housing()
    X = housing.data
    y = housing.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    # Sidebar controls
    st.sidebar.subheader("Model Parameters")
    max_depth = st.sidebar.slider("Max Depth:", 1, 15, 5)
    min_samples = st.sidebar.slider("Min Samples Split:", 2, 20, 2)

    # Train model
    reg = DecisionTreeRegressor(
        max_depth=max_depth,
        min_samples_split=min_samples,
        random_state=42
    )
    reg.fit(X_train, y_train)

    # Predictions
    y_pred_train = reg.predict(X_train)
    y_pred_test = reg.predict(X_test)

    # Metrics
    train_mse = mean_squared_error(y_train, y_pred_train)
    test_mse = mean_squared_error(y_test, y_pred_test)
    train_mae = mean_absolute_error(y_train, y_pred_train)
    test_mae = mean_absolute_error(y_test, y_pred_test)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Test MSE", f"{test_mse:.4f}")
    with col2:
        st.metric("Test MAE", f"{test_mae:.4f}")
    with col3:
        st.metric("Tree Depth", reg.get_depth())
    with col4:
        st.metric("Leaf Nodes", reg.get_n_leaves())

    # Visualization
    st.subheader("Predictions vs Actual")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.scatter(y_test, y_pred_test, alpha=0.6)
    ax1.plot([y_test.min(), y_test.max()], [
             y_test.min(), y_test.max()], 'r--', lw=2)
    ax1.set_xlabel("Actual Values")
    ax1.set_ylabel("Predicted Values")
    ax1.set_title("Predictions vs Actual (Test Set)")

    residuals = y_test - y_pred_test
    ax2.hist(residuals, bins=30, edgecolor='black')
    ax2.set_xlabel("Residuals")
    ax2.set_title("Residuals Distribution")

    st.pyplot(fig)

    # Feature importance
    st.subheader("Feature Importance")
    importance_df = pd.DataFrame({
        'Feature': housing.feature_names,
        'Importance': reg.feature_importances_
    }).sort_values('Importance', ascending=False)

    fig, ax = plt.subplots()
    ax.barh(importance_df['Feature'], importance_df['Importance'])
    st.pyplot(fig)

# ==================== PRUNING COMPARISON ====================
elif page == "🔧 Pruning Comparison":
    st.header("Pre-Pruning vs Post-Pruning")

    # Load Iris data
    iris = load_iris()
    X = iris.data
    y = iris.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    col1, col2 = st.columns(2)

    # Pre-Pruning
    with col1:
        st.subheader("Pre-Pruning (Early Stopping)")
        max_depth_pre = st.slider("Max Depth:", 1, 15, 3)
        min_samples_pre = st.slider("Min Samples Split:", 2, 20, 5)

        clf_pre = DecisionTreeClassifier(
            max_depth=max_depth_pre,
            min_samples_split=min_samples_pre,
            random_state=42
        )
        clf_pre.fit(X_train, y_train)

        acc_pre = accuracy_score(y_test, clf_pre.predict(X_test))

        st.metric("Test Accuracy", f"{acc_pre:.4f}")
        st.write(f"Tree Depth: {clf_pre.get_depth()}")
        st.write(f"Leaf Nodes: {clf_pre.get_n_leaves()}")

    # Post-Pruning (without post-pruning for simplicity, showing full tree)
    with col2:
        st.subheader("No Pruning (Full Tree)")

        clf_full = DecisionTreeClassifier(random_state=42)
        clf_full.fit(X_train, y_train)

        acc_full = accuracy_score(y_test, clf_full.predict(X_test))

        st.metric("Test Accuracy", f"{acc_full:.4f}")
        st.write(f"Tree Depth: {clf_full.get_depth()}")
        st.write(f"Leaf Nodes: {clf_full.get_n_leaves()}")

    # Comparison
    st.subheader("Comparison Summary")
    comparison_data = {
        'Metric': ['Test Accuracy', 'Tree Depth', 'Leaf Nodes', 'Complexity'],
        'Pre-Pruned': [f"{acc_pre:.4f}", clf_pre.get_depth(), clf_pre.get_n_leaves(), 'Lower'],
        'Full Tree': [f"{acc_full:.4f}", clf_full.get_depth(), clf_full.get_n_leaves(), 'Higher']
    }
    st.dataframe(pd.DataFrame(comparison_data))

    st.info("""
    **Key Insights:**
    - Pre-pruned trees are simpler but may underfit
    - Full trees can overfit on training data
    - Balance is key for good generalization
    """)

# Footer
st.markdown("---")
st.markdown("🎓 Predictive Analysis with Decision Trees | Built with Streamlit")
