from sklearn.cluster import KMeans
from scipy.stats import shapiro
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew
import pandas as pd
from statsmodels.stats.multitest import multipletests
import scikit_posthocs as sp
import numpy as np
from scipy.stats import kruskal
from scipy.stats import levene
from statannotations.Annotator import Annotator



def test_levene(data, category_column, value_column):
    """
    Performs Levene's test to assess the equality of variances across groups.

    Parameters:
    - data: DataFrame containing the data to analyze.
    - category_column: Name of the categorical column to group by.
    - value_column: Name of the column containing values to compare.

    Returns:
    - result: Dictionary containing test statistic, p-value, interpretation, 
              and variance homogeneity status (homogeneous/heterogeneous).
    """
    # Group the data by the category column and extract the value column for each group
    groups = [group[value_column]
              for _, group in data.groupby(category_column)]

    # Perform Levene's test
    stat, p_value = levene(*groups)

    # Interpret results
    equal_variances = p_value > 0.05
    interpretation = "Equal variances" if equal_variances else "Unequal variances"
    homogeneity_status = "Homogeneous" if equal_variances else "Heterogeneous"

    result = {
        "test_statistic": stat,
        "p_value": p_value,
        "interpretation": interpretation,
        "homogeneity_status": homogeneity_status,
    }

    return result


def analyze_group_differences(data, category_column, value_column):
    """
    Performs Kruskal-Wallis H Test and calculates effect size (Eta-squared) to assess 
    differences across groups. Recommends pairwise testing if appropriate.

    Parameters:
    - data: DataFrame containing the data to analyze.
    - category_column: Name of the categorical column to group by.
    - value_column: Name of the column containing values to compare.

    Returns:
    - result: Dictionary containing test statistic, p-value, eta-squared, 
              and effect size interpretation.
    """
    from scipy.stats import kruskal

    # Ensure the category_column is treated as a categorical variable
    data[category_column] = data[category_column].astype('category')

    # Extract groups for the categories
    groups = [data[data[category_column] == category][value_column]
              for category in data[category_column].unique()]

    # Perform Kruskal-Wallis H Test
    stat, p = kruskal(*groups)

    # Calculate Eta-squared
    k = len(groups)  # Number of groups
    n = len(data)  # Total number of observations
    eta_squared = (stat - k + 1) / (n - k)

    # Interpret effect size
    if eta_squared < 0.01:
        effect = "Small Effect"
    elif eta_squared < 0.06:
        effect = "Medium Effect"
    else:
        effect = "Large Effect"

    # Print recommendation for pairwise testing
    if p < 0.05:
        print("Significant differences detected (p < 0.05). Consider performing pairwise comparisons.")
    else:
        print("No significant differences detected (p >= 0.05). Pairwise comparisons are not necessary.")

    result = {
        "test_statistic": stat,
        "p_value": p,
        "eta_squared": eta_squared,
        "effect_size_interpretation": effect,
    }

    return result


def detailed_group_analysis(data, category_column, value_column):
    """
    Analyzes differences across groups using Kruskal-Wallis H Test, Dunn's post hoc tests, 
    and calculates effect sizes and descriptive statistics.

    Parameters:
    - data: DataFrame containing the data to analyze.
    - category_column: Name of the categorical column to group by.
    - value_column: Name of the column containing values to compare.

    Returns:
    - styled_results: A styled DataFrame containing test results, effect sizes, 
                      and descriptive statistics.
    """
    # Ensure the category_column is treated as a categorical variable
    data[category_column] = data[category_column].astype('category')

    # Extract groups for the categories
    categories = data[category_column].cat.categories
    groups = [data[data[category_column] == category][value_column]
              for category in categories]

    # Perform Kruskal-Wallis H Test
    stat, p = kruskal(*groups)

    # Compute Dunn's post hoc tests
    dunn_raw = sp.posthoc_dunn(groups, p_adjust=None)
    dunn_bonferroni = sp.posthoc_dunn(groups, p_adjust='bonferroni')
    raw_p_values = dunn_raw.values[np.triu_indices(len(categories), 1)]
    _, fdr_p_values, _, _ = multipletests(raw_p_values, method='fdr_bh')

    # Define helper functions
    def compute_effect_size(group1, group2):
        pooled_std = np.sqrt(
            (np.std(group1, ddof=1)**2 + np.std(group2, ddof=1)**2) / 2)
        return (np.mean(group1) - np.mean(group2)) / pooled_std if pooled_std > 0 else np.nan

    def compute_difference(group1, group2, func):
        return func(group2) - func(group1)

    # Calculate descriptive statistics and effect sizes
    group_means = [np.mean(group) for group in groups]
    group_medians = [np.median(group) for group in groups]
    group_sds = [np.std(group, ddof=1) for group in groups]
    group_iqrs = [np.percentile(group, 75) -
                  np.percentile(group, 25) for group in groups]

    results = pd.DataFrame({
        "Group 1": [categories[i] for i in range(len(groups)) for j in range(i + 1, len(groups))],
        "Group 2": [categories[j] for i in range(len(groups)) for j in range(i + 1, len(groups))],
        "Median 1": [group_medians[i] for i in range(len(groups)) for j in range(i + 1, len(groups))],
        "Median 2": [group_medians[j] for i in range(len(groups)) for j in range(i + 1, len(groups))],
        "Mean Difference": [compute_difference(groups[i], groups[j], np.mean)
                            for i in range(len(groups)) for j in range(i + 1, len(groups))],
        "Median Difference": [compute_difference(groups[i], groups[j], np.median)
                              for i in range(len(groups)) for j in range(i + 1, len(groups))],
        "Raw p-value": raw_p_values,
        "Adjusted p-value (FDR)": fdr_p_values,
        "Adjusted p-value (Bonferroni)": dunn_bonferroni.values[np.triu_indices(len(categories), 1)],
        "Effect Size (Cohens d)": [compute_effect_size(groups[i], groups[j])
                                   for i in range(len(groups)) for j in range(i + 1, len(groups))],
    }).sort_values(by="Adjusted p-value (FDR)").reset_index(drop=True)
    
    # Define table styling
    def style_table(val, column):
        """
        Style cells based on p-value significance and Cohen's d thresholds.
        """
        if isinstance(val, (int, float)):
            if 'p-value' in column:  # For p-values
                if val < 0.05:
                    return 'background-color: lightgreen; color: black;'
                else:
                    return 'background-color: lightcoral; color: black;'  # Not significant
            elif 'Effect Size' in column:  # For Cohen's d (effect size)
                if abs(val) <= 0.2:  # No effect size
                    return 'background-color: darkred; color: white;'
                elif abs(val) > 0.2 and abs(val) <= 0.5:  # Small effect size
                    return 'background-color: lightcoral; color: black;'  # Yellow
                elif abs(val) > 0.5 and abs(val) <= 0.8:  # Medium effect size
                    return 'background-color: lightgoldenrodyellow; color: black;'  # Green
                elif abs(val) > 0.8 and abs(val) <= 1.3:  # Large effect size
                    return 'background-color: lightgreen; color: black;'  # Dark green
                elif abs(val) > 1.3:  # Very large effect size
                    return 'background-color: darkgreen; color: white;'

    styled_results = results.style.apply(
        lambda x: [style_table(v, 'Adjusted p-value (FDR)') for v in x],
        subset=['Adjusted p-value (FDR)', 'Adjusted p-value (Bonferroni)']
    ).apply(
        lambda x: [style_table(v, 'Effect Size (Cohens d)') for v in x],
        subset=['Effect Size (Cohens d)']
    )

    return styled_results


# Function to calculate descriptive statistics
def calculate_descriptive_stats(data, group_columns, value_column):
    stats = data.groupby(group_columns)[value_column].agg(
        ['count', 'mean', 'median', 'std', 'min', 'max']).reset_index()
    stats['skew'] = data.groupby(group_columns)[
        value_column].apply(skew).values
    return stats


def calculate_descriptive_stats(data, group_columns, value_column):
    """
    Calculates descriptive statistics for each group in the dataset.

    Parameters:
    - data: DataFrame containing the data to analyze.
    - group_columns: List of column names to group the data by.
    - value_column: Name of the column containing the values to analyze.

    Returns:
    - stats: DataFrame containing count, mean, median, std, min, max, and skew for each group.
    """
    stats = data.groupby(group_columns)[value_column].agg(
        ['count', 'mean', 'median', 'std', 'min', 'max']
    ).reset_index()
    stats['skew'] = data.groupby(group_columns)[
        value_column].apply(skew).values
    return stats


def calculate_iqr_bounds(series):
    """
    Calculates the IQR bounds for detecting outliers in a series.

    Parameters:
    - series: Pandas Series to calculate the bounds for.

    Returns:
    - lower_bound: Lower bound for outliers.
    - upper_bound: Upper bound for outliers.
    """
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    return Q1 - 1.5 * IQR, Q3 + 1.5 * IQR


def count_upper_bound_outliers(group, column):
    """
    Counts the number of upper-bound outliers in a group.

    Parameters:
    - group: DataFrame group to analyze.
    - column: Name of the column to check for outliers.

    Returns:
    - outlier_count: Count of outliers above the upper bound.
    """
    Q1, Q3 = calculate_iqr_bounds(group[column])
    IQR = Q3 - Q1
    upper_bound = Q3 + 1.5 * IQR
    lower_bound = Q1 - 1.5 * IQR
    print(f"Group: {group.name} | Q1: {Q1}, Q3: {Q3}, Lower Bound: {lower_bound}, Upper Bound: {upper_bound}")
    return (group[column] > upper_bound).sum()


def descriptive_statistics_and_outliers(data, group_columns, value_column):
    """
    Calculates descriptive statistics and identifies outliers globally for the dataset.

    Parameters:
    - data: DataFrame containing the data to analyze.
    - group_columns: List of column names to group the data by.
    - value_column: Name of the column containing the values to analyze.

    Returns:
    - results: Dictionary containing:
        - 'descriptive_stats': DataFrame with descriptive statistics.
        - 'outlier_counts': DataFrame with counts of outliers.
    """
    # Descriptive statistics
    descriptive_stats = calculate_descriptive_stats(
        data, group_columns, value_column)

    # Calculate global IQR bounds
    Q1 = data[value_column].quantile(0.25)
    Q3 = data[value_column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    # Count outliers globally
    outlier_counts = data[data[value_column] > upper_bound].groupby(
        group_columns).size().reset_index(name='upper_bound_outliers')

    return {
        "descriptive_stats": descriptive_stats,
        "outlier_counts": outlier_counts,
    }


def analyze_and_visualize(data, group_column, value_column, cluster_column=None, palette='viridis', order=None, xrotation=0, figsize=(4, 2)):
    """
    Performs analysis including descriptive statistics, outlier detection, and visualization.

    Parameters:
    - data: DataFrame containing the data to analyze.
    - group_column: Name of the column to group the data by (e.g., categorical variable).
    - value_column: Name of the column containing the values to analyze.
    - cluster_column: Optional column for sorting the data (e.g., cluster values).
    - palette: Color palette for the boxplot.
    - order: Optional list specifying the order of categories for the group column.

    Returns:
    - descriptive_stats: DataFrame with descriptive statistics and outlier counts.
    """
    # Step 1: Calculate descriptive statistics and outlier counts
    results = descriptive_statistics_and_outliers(
        data, [group_column], value_column
    )

    # Extract descriptive stats and outlier counts
    descriptive_stats = results["descriptive_stats"]
    outlier_counts = results["outlier_counts"]

    # Merge results for a complete summary
    descriptive_stats = descriptive_stats.merge(
        outlier_counts, on=group_column, how='left'
    )
    descriptive_stats.rename(
        columns={'upper_bound_outliers': 'Outlier Count'}, inplace=True
    )

    # Apply order to descriptive_stats if specified
    if order:
        descriptive_stats[group_column] = pd.Categorical(
            descriptive_stats[group_column], categories=order, ordered=True
        )
        descriptive_stats.sort_values(by=group_column, inplace=True)

    # Step 2: Visualize data using a boxplot
    plt.figure(figsize=figsize)
    sns.boxplot(
        # Capitalize each value for the plot
        x=data[group_column].apply(lambda x: x.capitalize()),
        y=value_column,
        data=data,
        color='#5e7a5d',
        # Adjust order if specified
        order=[cat.capitalize() for cat in order] if order else None
    )

    plt.title("")
    plt.xticks(fontsize=8, rotation=xrotation)
    plt.yticks(fontsize=8)
    plt.xlabel('')
    plt.ylabel('Congestion Duration \n (min)', fontsize=9)
    plt.tight_layout()
    plt.show()


    return descriptive_stats



def remove_outliers_within_group(data, group_columns, value_column):
    """
    Removes outliers within each group based on IQR bounds.

    Parameters:
    - data: DataFrame containing the data to filter.
    - group_columns: List of column names to group by.
    - value_column: Name of the column to check for outliers.

    Returns:
    - filtered_data: DataFrame with outliers removed within each group.
    """
    def remove_outliers(group):
        # Calculate IQR for the group
        Q1 = np.percentile(group[value_column], 25)
        Q3 = np.percentile(group[value_column], 75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        # Filter rows within bounds
        return group[(group[value_column] >= lower_bound) &
                     (group[value_column] <= upper_bound)]

    # Apply the outlier removal function to each group
    filtered_data = data.groupby(group_columns).apply(
        remove_outliers).reset_index(drop=True)
    return filtered_data


def remove_outliers(data, value_column):
    """
    Removes outliers from a column based on IQR bounds.

    Parameters:
    - data: DataFrame containing the data to filter.
    - value_column: Name of the column to check for outliers.

    Returns:
    - filtered_data: DataFrame with outliers removed.
    """
    # Calculate IQR for the specified column
    Q1 = np.percentile(data[value_column].dropna(), 25)
    Q3 = np.percentile(data[value_column].dropna(), 75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    # Filter rows within bounds
    filtered_data = data[(data[value_column] >= lower_bound) &
                         (data[value_column] <= upper_bound)].copy()
    return filtered_data



def test_group_sizes(data, group_column):
    """
    Tests the variation in group sizes and prints group details.

    Parameters:
    - data: DataFrame containing the data to analyze.
    - group_column: Name of the column to group by (e.g., categorical variable).

    Returns:
    - result: Dictionary containing group sizes, variance, standard deviation, and interpretation.
    """
    # Calculate group sizes
    group_sizes = data.groupby(group_column).size()

    # Calculate variance and standard deviation of group sizes
    size_variance = group_sizes.var()
    size_std = group_sizes.std()

    # Interpretation
    # Example threshold for "significant" variation
    threshold = group_sizes.mean() * 0.5
    interpretation = (
        "Group sizes vary significantly."
        if size_std > threshold
        else "Group sizes are relatively consistent."
    )

    # Return results
    return {
        "group_sizes": group_sizes.to_dict(),
        "interpretation": interpretation,
    }


def calculate_summary_table(data, column):
    """
    Calculate counts and percentages for a categorical feature
    and return a summary table.
    """
    counts = data[column].value_counts()
    percentages = data[column].value_counts(normalize=True) * 100
    summary_table = pd.concat([counts, percentages], axis=1)
    summary_table.columns = ['Count', 'Percentage']
    summary_table.reset_index(inplace=True)
    summary_table.rename(columns={'index': column}, inplace=True)
    return summary_table

# Visualization Function for Categorical Data


def plot_categorical_distribution(data, column, figsize=(8, 3), xrotation=0, order=None):
    """
    Plot a bar chart for the counts of a categorical feature.
    """
    plt.figure(figsize=figsize)
    sns.barplot(x=column, y='Count', data=data, palette='viridis', order=order)
    plt.ylabel('Count')
    plt.xlabel('')
    plt.xticks(rotation= xrotation) # Rotate x-axis labels for better readability
    plt.show()


def test_normality(data, column, remove_outliers=True, apply_log_transform=True):
    """
    Tests for normality of a dataset using Shapiro-Wilk test and optionally returns processed datasets.

    Parameters:
    - data: DataFrame containing the data to analyze.
    - column: Name of the column to test for normality.
    - remove_outliers: Boolean indicating whether to test normality after removing outliers.
    - apply_log_transform: Boolean indicating whether to test normality after applying log transformation.

    Returns:
    - results: Dictionary containing normality test results for original, outlier-removed, and log-transformed data.
    - processed_data: Dictionary containing original, outlier-removed, and log-transformed datasets (if applicable).
    """
    results = {}
    processed_data = {"original": data}

    # Original data normality test
    stat_original, p_original = shapiro(data[column])
    results['original'] = {
        "test_statistic": stat_original,
        "p_value": p_original,
        "normal": p_original > 0.05,
        "skewness": data[column].skew()
    }
    print(f"Original dataset: {'Normally distributed' if p_original > 0.05 else 'Not normally distributed'}")
    if p_original <= 0.05:
        print(f"  Skewness: {data[column].skew()}")

    # Outlier-removed data normality test
    if remove_outliers:
        Q1 = data[column].quantile(0.25)
        Q3 = data[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        data_outlier_removed = data[(data[column] >= lower_bound) & (
            data[column] <= upper_bound)]
        processed_data["outlier_removed"] = data_outlier_removed
        stat_outlier, p_outlier = shapiro(data_outlier_removed[column])
        results['outlier_removed'] = {
            "test_statistic": stat_outlier,
            "p_value": p_outlier,
            "normal": p_outlier > 0.05,
            "skewness": data_outlier_removed[column].skew()
        }
        print(f"Outlier-removed dataset: {'Normally distributed' if p_outlier > 0.05 else 'Not normally distributed'}")
        if p_outlier <= 0.05:
            print(f"  Skewness: {data_outlier_removed[column].skew()}")

    # Log-transformed data normality test
    if apply_log_transform:
        data[f"{column}_log"] = np.log1p(data[column])
        processed_data["log_transformed"] = data
        stat_log, p_log = shapiro(data[f"{column}_log"])
        results['log_transformed'] = {
            "test_statistic": stat_log,
            "p_value": p_log,
            "normal": p_log > 0.05,
            "skewness": data[f"{column}_log"].skew()
        }
        print(f"Log-transformed dataset: {'Normally distributed' if p_log > 0.05 else 'Not normally distributed'}")
        if p_log <= 0.05:
            print(f"  Skewness: {data[f'{column}_log'].skew()}")

    return results, processed_data



# Function to calculate WCSS and plot the elbow graph
def elbow_method(data, feature, max_clusters=10):
    # Reshape the feature for clustering
    feature_values = data[feature].dropna().values.reshape(-1, 1)

    # Calculate WCSS for different k values
    wcss = []
    for k in range(1, max_clusters + 1):
        kmeans = KMeans(n_clusters=k, random_state=42)
        kmeans.fit(feature_values)
        wcss.append(kmeans.inertia_)  # WCSS

    # Plot the elbow graph
    plt.figure(figsize=(3, 2))
    plt.plot(range(1, max_clusters + 1), wcss, marker='o', linestyle='--')
    plt.title(f"Elbow Method for {feature}")
    plt.xlabel("Number of Clusters (k)")
    plt.ylabel("Within-Cluster Sum of Squares (WCSS)")
    plt.xticks(range(1, max_clusters + 1))
    plt.grid()
    plt.show()

# Define a function to cluster and create categories


def create_clusters(data, feature, n_clusters=4):
    # Reshape the feature for clustering
    feature_values = data[feature].dropna().values.reshape(-1, 1)

    # Apply k-means clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    data[f'{feature}_cluster'] = np.nan  # Initialize cluster column
    data.loc[data[feature].notna(), f'{feature}_cluster'] = kmeans.fit_predict(
        feature_values)

    # Get cluster centers (sorted)
    thresholds = sorted(kmeans.cluster_centers_.flatten())
    print(f"Cluster thresholds for {feature}: {thresholds}")

    # Map clusters to descriptive labels
    cluster_labels = [f"Group {i+1}" for i in range(n_clusters)]
    data[f'{feature}_category'] = data[f'{feature}_cluster'].map(
        lambda x: cluster_labels[int(x)] if not pd.isna(x) else np.nan)
    return thresholds


def process_max_value_column(data, prefix):
    """
    Processes columns starting with a specific prefix by:
    - Extracting the column with the maximum value for each row.
    - Cleaning up the column names by removing the prefix.
    - Dropping the original columns.

    Parameters:
    - data: DataFrame to process.
    - prefix: String prefix of the columns to process (e.g., 'accident_location' or 'max_speed').

    Returns:
    - data: DataFrame with a new column named after the prefix, containing the processed values.
    """
    # Extract columns related to the prefix
    relevant_columns = [col for col in data.columns if col.startswith(prefix)]

    # Determine the column with the maximum value for each row and assign its name
    data[prefix] = data[relevant_columns].idxmax(axis=1)

    # Clean up the column values by removing the prefix
    data[prefix] = data[prefix].str.replace(f"{prefix}_", "", regex=False)

    # Drop the original columns
    data.drop(columns=relevant_columns, inplace=True)

    return data


def create_annotated_boxplot(data, x_col, y_col, severity_order, results, pval_col, ylabel, palette='viridis', figsize=(10, 5)):
    """
    Create a boxplot with annotated p-values for pairwise comparisons.

    Parameters:
    - data (DataFrame): The data containing the variables to plot.
    - x_col (str): Column name for the x-axis variable.
    - y_col (str): Column name for the y-axis variable.
    - severity_order (list): Order of categories for the x-axis.
    - results (DataFrame): DataFrame containing the pairwise comparisons and adjusted p-values.
    - pval_col (str): Column name for the FDR-adjusted p-values in the results DataFrame.
    - ylabel (str): Label for the y-axis.
    - palette (str): Color palette for the boxplot (default: 'viridis').
    - figsize (tuple): Size of the figure (default: (10, 5)).

    Returns:
    - None
    """
    # Create the boxplot
    fig, ax = plt.subplots(figsize=figsize)
    sns.boxplot(
        data=data,
        x=x_col,
        y=y_col,
        ax=ax,
        palette=palette,
        order=severity_order
    )

    # Define the pairwise comparisons
    pairs = [(severity_order[i], severity_order[j]) for i in range(
        len(severity_order)) for j in range(i + 1, len(severity_order))]

    # Create an Annotator object
    annotator = Annotator(ax, pairs, data=data, x=x_col,
                          y=y_col, order=severity_order)

    # Extract p-values in the same order as pairs
    pvalues = [results[
        ((results['Group 1'] == pair[0]) & (results['Group 2'] == pair[1])) |
        ((results['Group 1'] == pair[1]) & (results['Group 2'] == pair[0]))
    ][pval_col].values[0]
        for pair in pairs
    ]

    # Annotate the plot with FDR-adjusted p-values
    annotator.set_pvalues_and_annotate(pvalues)

    # Clean up the plot
    sns.despine()
    ax.set_xlabel("")  # Remove x-axis label (optional)
    ax.set_ylabel(ylabel)  # Update y-axis label
    plt.tight_layout()

    # Display the plot
    plt.show()

