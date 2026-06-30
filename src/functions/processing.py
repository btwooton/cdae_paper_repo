from rdkit.Chem import (
    AllChem, rdFingerprintGenerator,
    Descriptors
)
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KDTree
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import QuantileTransformer
from rdkit import RDLogger, DataStructs
from tqdm import tqdm
import pandas as pd
import numpy as np
import sqlalchemy as sqla
from matplotlib import pyplot as plt
import json
import os
from scipy.stats import false_discovery_control, mannwhitneyu


def compute_tanimoto_similarity(fps1, fps2):
    sims = np.zeros((len(fps1), len(fps2)))
    print("Computing Tanimoto Similarities")
    for i in tqdm(range(len(fps1))):
        row_sims = DataStructs.BulkTanimotoSimilarity(fps1[i], fps2)
        sims[i] = np.array(row_sims)
    return sims



def target_is_a(class_id, cname, ids_to_parents, cnames_to_ids):
    if pd.isna(class_id):
        return False
    
    is_a = cnames_to_ids.get(cname, np.nan) == class_id
    return is_a or target_is_a(
        ids_to_parents.get(class_id, np.nan), 
        cname,
        ids_to_parents,
        cnames_to_ids
    )


def fetch_ancestral_class(class_id, target_level, id2level, id2cname, id2parent):
    if id2level[class_id] <= target_level:
        return id2cname.get(class_id, np.nan)
    # get the id of the parent
    parent_id = id2parent[class_id]
    return fetch_ancestral_class(parent_id, target_level, id2level, id2cname, id2parent)


def fetch_molregnos_for_inchis(compound_data, conn):
    # get the distinct InchiKeys
    inchi_keys = list(
        compound_data[compound_data['INCHIKEY'].isna() == False]
        ['INCHIKEY'].unique()
    )
    sql_string = sqla.text(
        "SELECT molregno, standard_inchi_key " +
        "FROM compound_structures;"
    )
    chembl_df = pd.read_sql(sql=sql_string, con=conn)
    # filter out to only include those records with matching inchi
    filtered = chembl_df[chembl_df['standard_inchi_key'].isin(inchi_keys)]
    return filtered


def fetch_chembl_compound_properties(molregnos, conn):
    sql_string = sqla.text(
        "SELECT * FROM compound_properties "
    )
    chembl_df = pd.read_sql(sql=sql_string, con=conn)
    # filter out to only include those records that match molregnos
    filtered = chembl_df[chembl_df['molregno'].isin(molregnos)]
    return filtered


def fetch_chembl_structural_alerts(molregnos, conn):
    sql_string = sqla.text(
        "SELECT molregno, COUNT(alert_id) AS struct_alerts " +
        "FROM compound_structural_alerts " +
        "GROUP BY molregno"
    )
    alerts_df = pd.read_sql(sql=sql_string, con=conn)
    # filter out to only include those records that match molregnos
    filtered = alerts_df[alerts_df['molregno'].isin(molregnos)]
    return filtered



def patch_imputed_np_likeness(compounds, imputed_nps):
    # merge in the imputed likeness on CanonicalSMILES
    merged = compounds.merge(
        imputed_nps, how='left',
        on='SMILES',
        suffixes=(None, '_y')
    )
    # fill in the missing np_likeness_score from the imputed values
    merged['np_likeness_score'] = (
        merged['np_likeness_score'].fillna(merged['np_likeness_score_y'])
    )
    # return the resulting dataframe
    result = (
        merged.drop(columns=['np_likeness_score_y'])
        .fillna({'np_likeness_imputed': 'N'})
    )
    return result


def get_imputed_np_likeness(compounds, save_path):
    # extract the distinct smiles
    smiles = (
        compounds[
            ~compounds['SMILES'].isna()
        ]['SMILES'].unique()
    )
    # get the fingerprint generator
    # get the fingerprint for each distinct smiles
    morgan_fps = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
        # convert to a numpy array
        fp_arr = np.zeros((0,), dtype='uint8')
        DataStructs.ConvertToNumpyArray(fp, fp_arr)
        morgan_fps.append(fp_arr)
    
    morgan_fps = np.array(morgan_fps)
    # create a dataframe with the fingerprint features
    fp_feats = pd.DataFrame({
        'SMILES': smiles,
        **{
            f'fp_feat{i}': morgan_fps[:, i] for i in range(morgan_fps.shape[1])
        }
    })
    # merge the fingerprint features into the full compounds
    merged = compounds.merge(fp_feats, how='left', on='SMILES')
    modeling_columns = [
        'SMILES', 'full_mwt',
        'hba', 'hbd', 'psa', 'rtb', 'alogp',
        *[f'fp_feat{i}' for i in range(morgan_fps.shape[1])],
        'np_likeness_score',
    ]
    # get the modeling set
    modeling_set = merged[
        ~merged['SMILES'].isna()
    ][modeling_columns].drop_duplicates()
    # get the dev set and the impute set
    dev_set = modeling_set[~modeling_set['np_likeness_score'].isna()]
    impute_set = modeling_set[modeling_set['np_likeness_score'].isna()]

    # split the dev set into training and test sets
    train_set, test_set = train_test_split(dev_set, test_size=0.15, random_state=913)

    # create the random forest regressor
    reg = RandomForestRegressor(
        max_depth=80,
        n_estimators=150, 
        random_state=913
    )

    # fit the model to the training set and evaluate on the test set
    reg.fit(train_set.drop(columns=['SMILES', 'np_likeness_score']), train_set['np_likeness_score'])
    test_score = reg.score(test_set.drop(columns=['SMILES', 'np_likeness_score']), test_set['np_likeness_score'])

    # plot the true vs predicted np likeness scores and save plot to the results folder
    plt.scatter(test_set['np_likeness_score'], reg.predict(test_set.drop(columns=['SMILES', 'np_likeness_score'])))
    plt.xlabel('True np_likeness_score')
    plt.ylabel('Predicted np_likeness_score')
    plt.title('True vs Predicted np_likeness_score (R^2 {:.2f})'.format(test_score))
    plt.savefig(os.path.join(save_path, 'np_likeness_score_true_vs_predicted.png'))

    print(f"Regressor has a test score of {test_score}")
    # now used the trained model to predict the impute set
    predictions = reg.predict(impute_set.drop(columns=['SMILES', 'np_likeness_score']))
    # now place the results in a dataframe
    imputed = pd.DataFrame({
        'SMILES': impute_set['SMILES'],
        'np_likeness_score': predictions,
        'np_likeness_imputed': 'Y'
    })
    # return the model score and the imputed np_likness scores
    return imputed


def patch_missing_props(compounds, missing_properties):
    # merge the missing properties into the compounds
    merged = compounds.merge(
        missing_properties, 
        left_on='SMILES',
        right_on='canonical_smiles',
        how='left',
        suffixes=('_x', '_y')
    )
    # extract all column names that end in '_x' suffix
    left_cols = [
        col for col in merged.columns
        if col.endswith('_x')
    ]
    # loop over all left_cols and fill them with contents in _ys
    for col in left_cols:
        prefix = col.rstrip('_x')
        merged[col] = merged[col].fillna(merged[f'{prefix}_y'])
    # drop all columns that end in '_y' and rename all left cols
    result = (
        merged.drop(columns=[col for col in merged.columns if col.endswith('_y')])
        .rename(columns={
            col: col.rstrip('_x') for col in left_cols
        })
    )
    return result

def get_match_quality(df1, df2, variables):
    # store the match quality p-values in a dictionary
    match_qualities = {}
    # loop over all variables and calculate the match quality
    for var in variables:
        # compute the pvalue of the match quality on var with mannwhitneyu
        result = mannwhitneyu(df1[var], df2[var])
        # add the pvalue to the match_qualities dictionary
        match_qualities[var] = result.pvalue
    return match_qualities

def get_candidate_chiefs_knn(pharos_compounds, chief_compounds, properties, k=20, dist_threshold=0.1):
    # filter down the pharos compounds to only include those that are not in the chief compounds
    pharos_compounds_filtered = pharos_compounds[
        ~pharos_compounds['CID'].isin(chief_compounds['CID'])
    ][['CID', *properties]].reset_index(drop=True)
    # get the chief compounds properties
    chief_compound_properties = chief_compounds[properties].to_numpy()
    # extract the property columns as numpy arrays
    pharos_compound_props = pharos_compounds_filtered[properties].to_numpy()
    # use a quantile transformer to normalize the properties
    qt = QuantileTransformer(output_distribution='normal')
    pharos_compound_props = qt.fit_transform(pharos_compound_props)
    chief_compound_properties = qt.transform(chief_compound_properties)
    # now create a KDTree from the pharos_compound_properties
    kd_tree = KDTree(pharos_compound_props)
    # keep track of which compounds where matched to each chief
    matched_compounds = {
        'chief_CID': [],
        'matched_CID': [],
        'distance': []
    }
    matched_indices = set()
    # loop over the chief compound properties and find the k nearest neighbors
    print("Getting candidate chiefs via KNN...")
    for i in tqdm(range(len(chief_compound_properties))):
        # get the nearest neighbors
        dists, indices = kd_tree.query(chief_compound_properties[i].reshape(1, -1), k=k)
        # flatten the dists and indices
        dists_flat = dists.flatten()
        indices_flat = indices.flatten()
        # filter out the indices that are too far away
        indices_filt = indices_flat[dists_flat <= dist_threshold]
        # add the indices to the matched indices
        matched_indices.update(indices_filt)
        # add the match correspondence to the matched_compounds dictionary
        matched_compounds['chief_CID'].extend([chief_compounds.iloc[i]['CID']] * len(indices_filt))
        matched_compounds['matched_CID'].extend(pharos_compounds_filtered.iloc[indices_filt]['CID'].values)
        matched_compounds['distance'].extend(dists_flat[dists_flat <= dist_threshold])
    # now get the matches
    matches_df = pharos_compounds_filtered.iloc[list(matched_indices)].reset_index(drop=True)
    # now compute the match quality
    match_quality = get_match_quality(chief_compounds, matches_df, properties)
    # get the match correspondence as a dataframe
    match_correspondence = pd.DataFrame(matched_compounds)
    # now return the matches and the match quality
    return matches_df, match_quality, match_correspondence



def get_candidate_chiefs(pharos_compounds, chief_compounds):
    pharos_compounds_filtered = pharos_compounds[
        ~pharos_compounds['CID'].isin(chief_compounds['CID']) &
        (pharos_compounds['mw_freebase'] <= chief_compounds['mw_freebase'].max()) &
        (pharos_compounds['mw_freebase'] >= chief_compounds['mw_freebase'].min()) &
        (pharos_compounds['SMILES'].str.len() >= 5)
    ]
    # now get the distinct smiles/CID combinations
    pharos_distinct = pharos_compounds_filtered[['CID', 'SMILES']].drop_duplicates().reset_index()
    # now get molecules for all compounds
    chief_mols = [Chem.MolFromSmiles(smi) for smi in chief_compounds['SMILES']]
    query_mols = [Chem.MolFromSmiles(smi) for smi in pharos_distinct['SMILES']]
    # now get the fingerprint generator
    top_gen = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048)
    # now get fingerprints for all molecules
    chief_fps = [
        top_gen.GetCountFingerprint(mol)
        for mol in chief_mols
    ]
    query_fps = [
        top_gen.GetCountFingerprint(mol)
        for mol in query_mols
    ]
    # now compute the Tanimoto similarities
    sims = compute_tanimoto_similarity(query_fps, chief_fps)
    # now get matches for query compounds
    matches = np.where(sims >= 0.95)
    # collate the matches into a dataframe
    matches_df = pd.DataFrame(data=np.vstack(matches).T, columns=['query_idx', 'chief_idx'])
    matches_df_scored = matches_df.assign(
        similarity=lambda x: sims[x['query_idx'], x['chief_idx']],
        query_CID=lambda x: x['query_idx'].apply(lambda idx: pharos_distinct.iloc[idx]['CID']),
        chief_CID=lambda x: x['chief_idx'].apply(lambda idx: chief_compounds.iloc[idx]['CID'])
    )
    return matches_df_scored


def get_chembl_target_classnames_to_shortnames(config):
    # load in and create a mapping from target classnames to shortnames
    with open(os.path.join(config['PATH']['raw'], 'chembl/chembl_protein_classifications.json')) as json_file:
        protein_classifications = json.load(json_file)
    # create a mapping from pref_names to short_names
    mappings = {}
    for clf in protein_classifications['protein_classifications']:
        mappings[clf['pref_name']] = clf['short_name']
    return mappings


def get_txm_similarities(txm_vectors, similarity_func):
    similarities = np.zeros((txm_vectors.shape[0], txm_vectors.shape[0]))
    for i in range(len(txm_vectors)):
        for j in range(len(txm_vectors)):
            similarities[i, j] = similarity_func(txm_vectors[i], txm_vectors[j])
    return similarities


def get_txm_set_vectors(txm_sets, txm_col, element_col, delimiter='|'):
    # first group by txm and construct a delimited string of elements for each txm
    txm_grouped = (
        txm_sets.groupby(txm_col)[element_col].unique()
        .reset_index()
        .assign(
            element_sequence=lambda x: x[element_col].apply(lambda elements: delimiter.join(elements))
        ).sort_values(by=txm_col)
    )
    # now construct the vectorizer
    vectorizer = CountVectorizer(tokenizer=lambda str: str.split(delimiter), binary=True, token_pattern=None)
    # vectorize the element sequences
    txm_vectors = vectorizer.fit_transform(txm_grouped['element_sequence']).toarray()
    return txm_vectors, txm_grouped[txm_col]


def get_txm_species_similarities(species_txms, similarity_func):
    txm_set_vectors, txm_labels = get_txm_set_vectors(species_txms, 'TXMCleaned', 'Species')
    similarities =  get_txm_similarities(txm_set_vectors, similarity_func)
    return pd.DataFrame(similarities, index=txm_labels, columns=txm_labels)


def get_txm_chief_compound_similarity(txm_compounds, similarity_func):
    txm_set_vectors, txm_labels = get_txm_set_vectors(txm_compounds, 'TXMCleaned', 'INCHIKEY')
    similarities = get_txm_similarities(txm_set_vectors, similarity_func)
    return pd.DataFrame(similarities, index=txm_labels, columns=txm_labels)


def get_txm_chief_distribution_similarity(txm_target_counts, similarity_func):
    # get the txm chief distribution vectors
    txm_vectors = np.vstack([
        df['target_proportion'].values
        for df in txm_target_counts.values()
    ])
    # get the similarities
    similarities = get_txm_similarities(txm_vectors, similarity_func)
    return pd.DataFrame(similarities, index=txm_target_counts.keys(), columns=txm_target_counts.keys())


def get_txm_chief_affinity_similarity(txm_target_affinities, similarity_func, normalize=True):
    # get the txm chief affinity vectors
    txm_vectors = txm_target_affinities.to_numpy()
    # get the similarities
    similarities = get_txm_similarities(txm_vectors, similarity_func)
    if normalize:
        # scale values while ignoring the diagonal
        similarities = (similarities - similarities.min()) / (similarities.max() - similarities.min())
    return pd.DataFrame(similarities, index=txm_target_affinities.index, columns=txm_target_affinities.index)


def get_txm_target_distribution_synth_generator(txm_chief_compounds, chief_associations, txm_target_counts):
    # count the number of chief compounds for each txm
    txm_chief_comp_counts = txm_chief_compounds.groupby('TXMCleaned')['INCHIKEY'].nunique().reset_index()
    # create the synthetic txm target distribution vector generator
    def txm_target_distribution_synth_generator():
        # sample randomly from the list of compound counts
        count = np.random.choice(txm_chief_comp_counts['INCHIKEY'])
        # randomly sample from the set of chief compounds
        chief_compounds = np.random.choice(
            txm_chief_compounds['INCHIKEY'].unique(),
            size=count, replace=False
        )
        # filter the chief associations to only include those for the sampled compounds
        chief_associations_sample = chief_associations[
            chief_associations['standard_inchi_key'].isin(chief_compounds)
        ]
        # now group the chief associations by pref_name and get the number of compounds per target
        target_ligand_frequencies_sample = chief_associations_sample.groupby('target_name')['standard_inchi_key'].nunique().to_dict()
        # now construct the vector data
        vector_data = np.array([
            target_ligand_frequencies_sample.get(target, 0) / count
            for target in txm_target_counts['Africa']['Target Name']
        ])
        return vector_data
    return txm_target_distribution_synth_generator


def get_txm_target_affinity_synth_generator(txm_chief_compounds, chief_associations, txm_target_affinity_matrix):
    # count the number of chief compounds for each txm
    txm_chief_comp_counts = txm_chief_compounds.groupby('TXMCleaned')['INCHIKEY'].nunique().reset_index()
    # compute the pChEMBL values for the associations
    chief_associations_pchembl = chief_associations.assign(
        pChEMBL=lambda x: -np.log10(x['standard_value'] / 1e9 + 0.0000001)
    )
    # create the synthetic txm target affinity vector generator
    def txm_target_affinity_synth_generator():
        # sample randomly from the list of compound counts
        count = np.random.choice(txm_chief_comp_counts['INCHIKEY'])
        # randomly sample from the set of chief compounds
        chief_compounds = np.random.choice(
            chief_associations['standard_inchi_key'].unique(),
            size=count, replace=False
        )
        # filter the chief associations to only include those for the sampled compounds
        chief_associations_sample = chief_associations_pchembl[
            chief_associations_pchembl['standard_inchi_key'].isin(chief_compounds)
        ]
        # now get the median pChEMBL value for each target
        median_pchembls = chief_associations_sample.groupby('target_name')['pChEMBL'].median().to_dict()
        # now construct the synthetic txm target affinity vector
        vector_data = np.array([
            median_pchembls.get(target, 0)
            for target in txm_target_affinity_matrix.columns
        ])
        return vector_data
    return txm_target_affinity_synth_generator


def generate_synthetic_txm_binomial(sampling_rates, vector_size):
    # first sample a sampling rate location at random
    rate_loc = np.random.choice(sampling_rates)
    # sample a rate from a normal distribution with mean loc and std = var_smoothing
    rate = np.random.normal(loc=rate_loc, scale=rate_loc/5)
    if rate < 0 or rate > 1:
        rate = rate_loc
    # now pull a single draw from a |V| dimensional binomial distribution
    vector = np.random.binomial(1, p=[rate] * vector_size)
    return vector


def run_synthetic_txm_simulation(synth_generator, similarity_func, rounds=5000):
    # save the similarities in a list
    similarities = []
    for _ in tqdm(range(rounds)):
        # generate two synthetic species sets
        txm1 = synth_generator()
        txm2 = synth_generator()
        # now compute the overlap coefficient between the two
        sim = similarity_func(txm1, txm2)
        similarities.append(sim)
    # return the similarities
    return np.array(similarities)


def get_probabilities_df(similarities, synth_generator, similarity_func, 
                          sim_rounds=10000, method='two', fdr_correction=True, normalize_similarities=False):
    # first run the simulation for specified number of rounds to get similarities
    simulated_similarities = run_synthetic_txm_simulation(synth_generator, similarity_func, rounds=sim_rounds)
    if normalize_similarities:
        simulated_similarities = (
            (simulated_similarities - simulated_similarities.min()) / 
            (simulated_similarities.max() - simulated_similarities.min())
        )
    # now get the probabilities for the similarities
    probabilities = np.zeros(similarities.shape)
    for i in range(len(similarities)):
        for j in range(len(similarities)):
            # get the similarity
            sim = similarities.iloc[i, j]
            # get the probability for the similarity
            prob = (simulated_similarities >= sim).sum() / simulated_similarities.shape[0]
            if method == 'two':
                prob_less = (simulated_similarities <= sim).sum() / simulated_similarities.shape[0]
                prob = min(prob, prob_less) * 2
            probabilities[i, j] = prob
    probs_df = pd.DataFrame(data=probabilities, index=similarities.index, columns=similarities.columns)
    if fdr_correction:
        # perform benjamini hoschberg correction of the p-values
        probs = np.array([
            probs_df.iloc[i, j] 
            for i in range(probs_df.shape[0]-1)
            for j in range(i+1, probs_df.shape[1])
        ])
        adjusted_probs = false_discovery_control(probs)
        k = 0
        for i in range(probs_df.shape[0]-1):
            for j in range(i+1, probs_df.shape[1]):
                idx = probs_df.index[i]
                col = probs_df.columns[j]
                probs_df.at[idx, col] = adjusted_probs[k]
                probs_df.at[col, idx] = adjusted_probs[k]
                k += 1
    # return the results
    return probs_df, simulated_similarities


def format_cas_number(cas):
    if pd.isna(cas):
        return cas
    cas_str = str(int(cas))
    return cas_str[:-3] + '-' + cas_str[-3:-1] + '-' + cas_str[-1]


def scale_similarity_matrix(similarity_matrix):
    # Ensure the input is a numpy array
    similarity_matrix = np.asarray(similarity_matrix)
    
    # Get the diagonal (identity similarities)
    diagonal = np.diag(similarity_matrix)
    
    # Mask the diagonal values with NaN
    masked_matrix = similarity_matrix.copy()
    np.fill_diagonal(masked_matrix, np.nan)
    
    # Reshape the matrix to 2D array excluding the diagonal for scaling
    non_diagonal_values = masked_matrix[~np.isnan(masked_matrix)].reshape(-1, 1)
    
    # Scale the non-diagonal values
    scaler = QuantileTransformer()
    scaled_non_diagonal_values = scaler.fit_transform(non_diagonal_values)
    
    # Replace the non-diagonal values with the scaled values
    scaled_matrix = masked_matrix.copy()
    scaled_matrix[~np.isnan(masked_matrix)] = scaled_non_diagonal_values.ravel()
    
    # Restore the original diagonal values
    np.fill_diagonal(scaled_matrix, diagonal)
    
    return scaled_matrix


def get_rdkit_molecular_descriptors_for_ligands(smiles):
    descriptor_data = []
    for smi in tqdm(smiles):
        mol = Chem.MolFromSmiles(smi)
        descriptors = Descriptors.CalcMolDescriptors(mol)
        descriptors['canonical_smiles'] = smi
        descriptor_data.append(descriptors)
    return pd.DataFrame(descriptor_data)


def get_rdkit_fingerprints_for_ligands(smiles):
    print("Getting molecules for ligands")
    mols = [
        Chem.MolFromSmiles(smi) 
        for smi in tqdm(smiles)
    ]
    # now get the fingerprint generators
    print("Computing fingerprints")
    top_gen = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048)
    ap_gen = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048)
    ecfp_gen = rdFingerprintGenerator.GetMorganGenerator(fpSize=2048, radius=2)
    top_fps = [
        np.array(top_gen.GetCountFingerprint(mol).ToList())
        for mol in tqdm(mols)
    ]
    ap_fps = [
        np.array(ap_gen.GetCountFingerprint(mol).ToList())
        for mol in tqdm(mols)
    ]
    ecfp_fps = [
        np.array(ecfp_gen.GetCountFingerprint(mol).ToList())
        for mol in tqdm(mols)
    ]
    return np.array(top_fps), np.array(ap_fps), np.array(ecfp_fps)


def get_desirable_fractions(compound_sets, set_labels, compare_cols, desirable_ranges):
    # create a dictionary to hold the desirable fractions
    desirable_fractions = {}
    # loop over all of the compound sets
    for i, cset in enumerate(compound_sets):
        # loop over all of the compare columns
        for j, col in enumerate(compare_cols):
            # get the desirable range
            min_val, max_val = desirable_ranges[j]
            # compute the fraction of compounds in the desirable range
            fraction = (
                (cset[col] >= min_val) &
                (cset[col] <= max_val)
            ).sum() / cset.shape[0]
            # add the fraction to the dictionary
            desirable_fractions[f"{set_labels[i]}_{col}"] = fraction
    return desirable_fractions
    