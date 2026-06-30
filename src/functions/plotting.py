import seaborn as sns
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import os
from matplotlib.ticker import FuncFormatter, PercentFormatter
import plotly.express as px


sort_order = {
    'chief': 0,
    'non-chief': 1,
    'candidate-chief': 2
}


def plot_compound_dist_comparison(compound_sets, set_labels, compare_col, save_path, xlim=None, des_range=None):
    data_concat = pd.concat([
        set_df.assign(
            label=[set_labels[i]] * len(set_df)
        )
        for i, set_df in enumerate(compound_sets)
    ]).reset_index().drop(columns='index').replace(
        [np.inf, -np.inf], np.nan   
    )
    plt.figure(figsize=(5, 5*4.8/6.4))
    g = sns.displot(
        data=data_concat, x=compare_col, 
        hue="label", kind="kde",
        common_norm=False, fill=True,
        #clip=(data_concat[compare_col].min(), data_concat[compare_col].max()),
        bw_adjust=1.5,
        cut=1,
        height=4,
    )
    if xlim:
        for ax in g.axes.flatten():
            ax.set_xlim(xlim)
    if des_range:
        for ax in g.axes.flatten():
            for v in des_range:
                ax.axvline(x=v, color='#000', linestyle='--', linewidth=1.5)
    vs_str = '_vs_'.join(set_labels)
    out_path = os.path.join(save_path, f'{vs_str}_{compare_col}.png')
    out_path_svg = os.path.join(save_path, f'{vs_str}_{compare_col}.svg')
    # Save the plot to a high dpi PNG file
    plt.savefig(out_path, dpi=300)
    # also save the plot to an svg file
    plt.savefig(out_path_svg, dpi=300, format='svg')
    plt.close()  # Close the plot to avoid displaying it inline


def plot_compound_violin_comparison(compound_sets, set_labels, compare_col, save_path):
    data_concat = pd.concat([
        set_df.assign(
            label=[set_labels[i]] * len(set_df)
        )
        for i, set_df in enumerate(compound_sets)
    ]).reset_index().drop(columns='index').replace(
        [np.inf, -np.inf], np.nan   
    )
    sns.violinplot(
        data=data_concat, x='label', y=compare_col,
        height=4
    )
    vs_str = '_vs_'.join(set_labels)
    out_path = os.path.join(save_path, f'{vs_str}_{compare_col}_violin.png')
    # Save the plot to a high dpi PNG file
    plt.savefig(out_path, dpi=300)
    plt.close()  # Close the plot to avoid displaying it inline
    

def plot_grouped_lipinski_comparison(compound_sets, set_labels, save_path):
    # concatenate all compound sets together and assign label column
    data_concat = pd.concat([
        set_df.assign(
            label=[set_labels[i]] * len(set_df)
        )
        for i, set_df in enumerate(compound_sets)
    ]).reset_index().drop(columns='index').replace(
        [np.inf, -np.inf], np.nan   
    )
    # get total counts for each label
    label_counts = (
        data_concat.groupby('label')
        .size().reset_index()
        .rename(columns={0: 'label_count'})
    )
    # compute grouped lipinski dataframe
    grouped_lipinski = data_concat[[
        'label', 'num_lipinski_ro5_violations'
    ]].groupby([
        'num_lipinski_ro5_violations', 'label'
    ]).size().reset_index().merge(
        label_counts,
        how='inner',
        on='label'
    ).assign(
        frequency=lambda x: x[0] / x['label_count'],
        sort_key=lambda x: x['label'].map(sort_order)
    ).sort_values(by='sort_key')
    plt.figure(figsize=(5, 5*4.8/6.4))
    g = sns.catplot(
        data=grouped_lipinski,
        kind='bar',
        x='num_lipinski_ro5_violations',
        y='frequency',
        hue='label',
        height=4
    )
    g.set_axis_labels('Lipinski Ro5 Violations', 'Frequency')
    vs_str = '_vs_'.join(set_labels)
    out_path = os.path.join(save_path, f'{vs_str}_num_lipinski_ro5_violations.png')
    out_path_svg = os.path.join(save_path, f'{vs_str}_num_lipinski_ro5_violations.svg')
    plt.savefig(out_path, dpi=300)
    plt.savefig(out_path_svg, dpi=300, format='svg')
    plt.close()


def plot_aggregate_grouped_lipinski_comparison(compound_sets, set_labels, save_path):
    # concatenate all compound sets together and assign label column
    data_concat = pd.concat([
        set_df.assign(
            label=[set_labels[i]] * len(set_df)
        )
        for i, set_df in enumerate(compound_sets)
    ]).reset_index().drop(columns='index').replace(
        [np.inf, -np.inf], np.nan   
    ).assign(
        lipinski_ro5_agg=lambda x: x['num_lipinski_ro5_violations'].apply(
           lambda val: '1 or more' if val >= 1 else '0'    
        )  
    )
    # get total counts for each label
    label_counts = (
        data_concat.groupby('label')
        .size().reset_index()
        .rename(columns={0: 'label_count'})
    )
    # compute grouped lipinski dataframe
    grouped_lipinski = data_concat[[
        'label', 'lipinski_ro5_agg'
    ]].groupby([
        'lipinski_ro5_agg', 'label'
    ]).size().reset_index().merge(
        label_counts,
        how='inner',
        on='label'
    ).assign(
        frequency=lambda x: x[0] / x['label_count'],
        sort_key=lambda x: x['label'].map(sort_order)
    ).sort_values(by='sort_key')
    g = sns.catplot(
        data=grouped_lipinski,
        kind='bar',
        x='lipinski_ro5_agg',
        y='frequency',
        hue='label',
        height=4
    )
    g.set_axis_labels('Lipinski Ro5 Violations', 'Frequency')
    vs_str = '_vs_'.join(set_labels)
    out_path = os.path.join(save_path, f'{vs_str}_lipinski_agg.png')
    out_path_svg = os.path.join(save_path, f'{vs_str}_lipinski_agg.svg')
    plt.savefig(out_path, dpi=300)
    plt.savefig(out_path_svg, dpi=300, format='svg')
    plt.close()


# Define a function to format colorbar ticks as percentages
def percent_formatter(x, _):
    return f"{x:.0%}"

def get_heatmap_chart_for_similarities(similarities, title):
    # use seaborn to get a high dpi heatmap for the similarity matrix
    fig, ax = plt.subplots(dpi=300)
    heatmap = sns.heatmap(similarities, annot=True, fmt=".0%", ax=ax, cmap='viridis', vmin=0, vmax=1)
    ax.set(ylabel="", xlabel="", title=title)
    # Get the colorbar object from the heatmap
    cbar = heatmap.collections[0].colorbar
    
    # Set the formatter for the colorbar ticks
    cbar.ax.yaxis.set_major_formatter(FuncFormatter(percent_formatter))
    return fig, ax


def get_heatmap_chart_for_pvalues(probabilities, title, fmt=".4f"):
    # use seaborn to get a high dpi heatmap for the similarity matrix
    fig, ax = plt.subplots(dpi=300)
    heatmap = sns.heatmap(
        probabilities, annot=True, fmt=fmt, ax=ax, 
        cmap='Reds', vmin=0, vmax=1,
        alpha=0.5
    )
    ax.set(ylabel="", xlabel="", title=title)
    return fig, ax

def plot_simulated_similarity_histogram(simulated_data, similarity_df, 
                                        label_threshold=0.5, yoffset=800, title='', xlim_low=0,
                                        xlabel='Similarity'):
    # generate the figure and axis
    fig, ax = plt.subplots(dpi=300)
    # plot the simulated data on a histogram
    ax.hist(simulated_data, bins=20)
    ax.set_xlim(xlim_low, 1.0)
    ax.set(xlabel=xlabel, ylabel='Frequency', title=title)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    # Add vertical lines for pairwise similarities
    similarity_count = 0
    for i in range(similarity_df.shape[0]):
        for j in range(i+1, similarity_df.shape[1]):
            similarity = similarity_df.iloc[i, j]
            name1 = similarity_df.index[i]
            name2 = similarity_df.columns[j]
            ax.axvline(x=similarity, color='red', linestyle='--')
            if similarity >= label_threshold:
                # compute difference between prev_sim and similarity
                if similarity_count == 0:
                    diff = 500
                else:
                    diff = np.abs(prev_sim - similarity)
                print(f"Name1: {name1}, Name2: {name2}, diff: {diff}'")
                ax.text(
                    similarity+(0.021 if diff <= 0.02 else 0), yoffset, f'{name1}-{name2}: {similarity:.0%}', 
                    rotation=90, color='red', ha='right', va='bottom',
                    fontsize='xx-small'
                )
            prev_sim = similarity
            similarity_count += 1
            
    return fig, ax


## HELPER FUNCTIONS
def get_top_level_class(row):
    if 'G protein' in row['class_level2']:
        return 'GPCR'
    elif row['class_level2'] == 'Membrane receptor':
        return 'Other membrane receptor'
    elif 'TRP' in row['component_synonym']:
        return 'Ion Channel - TRP'
    elif 'transporter' in row['class_level2']:
        return 'Transporter'
    elif 'ion channel' in row['class_level2']:
        return 'Ion Channel'
    else:
        return row['class_level2']

def get_second_level_class(row):
    if 'TRP' in row['component_synonym']:
        return 'VGC - TRP'
    else:
        return row['class_level2_short']
    
def get_chief_mappings_for_species_set(species, species_cids, chief_mappings):
    # filter down the species cids to only include specified species
    species_cids_filt = species_cids[species_cids['Species'].isin(species)]
    # filter down the chief mappings to only include CIDs in the filtered set
    chief_mappings_filt = chief_mappings[chief_mappings['CID'].isin(species_cids_filt['CID'])]
    # return result
    return chief_mappings_filt

def get_sunburst_plot_for_chief_mappings(chief_mappings, distinct_targets,
                                         chief_targets, target_class_name_mapping, 
                                         cdae_synonyms, title='Chief Ligand Target Distributions'):
    # get the target frequency counts for each distinct target
    target_frequency_counts = {
        target_name: len(
            chief_mappings[chief_mappings['Target'] == target_name]
        )
        for target_name in distinct_targets
    }
    # now construct a dataframe with the frequency counts
    target_frequency_df = pd.DataFrame({
        'Target Name': list(target_frequency_counts.keys()),
        'Number of Compounds': list(target_frequency_counts.values())
    })
    # now join in the class information
    target_frequencies_classed = target_frequency_df.merge(
        chief_targets[['target_name', 'protein_class_name', 'class_level2', 'class_level3', 'class_level4', 'target_id']],
        how='left',
        left_on='Target Name',
        right_on='target_name'
    )
    # now get shortname versions of classname columns in the target_frequencies table
    target_frequencies_short = target_frequencies_classed.assign(**{
        f"{colname}_short": lambda x, c=colname: x[c].map(target_class_name_mapping)
        for colname in ['class_level2', 'class_level3', 'class_level4', 'protein_class_name']
    })
    # now merge in the synonyms
    target_frequency_syn = target_frequencies_short.merge(
        cdae_synonyms,
        how='left',
        on='target_id'
    )
    # augment the data frame with hand tuned classes
    target_frequency_final = target_frequency_syn.assign(
        top_level_class=lambda x: x.apply(lambda row: get_top_level_class(row), axis=1),
        second_level_class=lambda x: x.apply(lambda row: get_second_level_class(row), axis=1)
    )
    fig = px.sunburst(
        target_frequency_final.sort_values(by='top_level_class'),
        path=['top_level_class', 'second_level_class', 'class_level4_short', 'component_synonym'],
        values='Number of Compounds',
        height=700,
        title=title
    )
    return fig, target_frequency_final


def compare_compound_sets(compound_sets, set_labels, compare_cols, save_path):
    for col in compare_cols:
        # set the xlim based on which column we are plotting
        if col == 'alogp':
            xlim = (-10, 10)
        elif col == 'mw_freebase':
            xlim = (0, 1000)
        else:
            xlim = None
        # set the des_range based on which column we are plotting
        if col == 'alogp':
            des_range = [1, 5]
        elif col == 'mw_freebase':
            des_range = [200, 500]
        elif col == 'qed_weighted':
            des_range = [0.4, 0.7]
        elif col == 'np_likeness_score':
            des_range = [0.5, 2.5]
        else:
            des_range = None
        plot_compound_dist_comparison(
            compound_sets, set_labels, col, save_path, xlim=xlim, des_range=des_range
        )
    # also generate a barplot for the lipinski ro5 violations
    plot_grouped_lipinski_comparison(compound_sets, set_labels, save_path)
    # also plot the aggregate lipinski violations
    plot_aggregate_grouped_lipinski_comparison(compound_sets, set_labels, save_path)
    