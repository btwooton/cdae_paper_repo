from .base_classes import BasePipeline, PipelineStep
from ..functions import utils, extraction, processing, plotting
import os
import sys
import sqlalchemy as sqla
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
import argparse
import json
import seaborn as sns


class PharosChiefPaperFiguresPipeline(BasePipeline):

    TXM_NAME_MAPPINGS = {
        'TCM': 'China',
        'TKM': 'Korea',
        'TJM': 'Japan',
        'TIM': 'India',
        'TAM': 'Africa',
        'TRM': 'S. America'
    }

    def __init__(self, name, config):
        super().__init__(name, config)
        self.config_obj = utils.build_config(self.config)
        self.get_pharos_relational_db_connection()
        self.out_path = os.path.join(self.config_obj['PATH']['data'], 'chief_paper')
        if not os.path.exists(self.out_path):
            os.makedirs(self.out_path)


    def get_pharos_relational_db_connection(self):
        self.pharos_engine = sqla.create_engine(self.config_obj['DATABASE']['pharos_sqlite'])


    def get_chief_associations(self, rerun=False):
        if not rerun and os.path.exists(os.path.join(self.out_path, 'chief_compound_target_associations.csv')):
            print("Skipping step: ", sys._getframe(0).f_code.co_name)
            return
        # get mappings from species to compound inchikeys for plant species and validated compounds
        with self.pharos_engine.connect() as conn:
            species_inchikeys = extraction.extract_plant_species_inchikey_mappings_from_pharos(conn)
        # get the compound target associations
        compound_target_associations = extraction.extract_compound_target_associations_from_pharos(self.pharos_engine)
        # filter the compound target associations to only include those that are chiefs, and that are for plant based compounds
        compound_target_associations_final = compound_target_associations[
            compound_target_associations['standard_inchi_key'].isin(species_inchikeys['INCHIKEY']) &
            (compound_target_associations['is_chief'] == 1)
        ]
        # write out the data
        compound_target_associations_final.to_csv(os.path.join(self.out_path, 'chief_compound_target_associations.csv'), index=False)


    def extract_chief_compounds_from_associations(self, rerun=False):
        if not rerun and os.path.exists(os.path.join(self.out_path, 'chief_compounds.csv')):
            print("Skipping step: ", sys._getframe(0).f_code.co_name)
            return
        # load in the compound target associations
        compound_target_associations = pd.read_csv(os.path.join(self.out_path, 'chief_compound_target_associations.csv'))
        # get the unique chief compounds
        chief_compounds = compound_target_associations[['standard_inchi_key', 'canonical_smiles']].drop_duplicates()
        # write out the data
        chief_compounds.to_csv(os.path.join(self.out_path, 'chief_compounds.csv'), index=False)


    def get_candidate_chief_compound_matches(self, rerun=False):
        if not rerun and os.path.exists(os.path.join(self.out_path, 'candidate_chief_compound_matches.csv')):
            print("Skipping step: ", sys._getframe(0).f_code.co_name)
            return
        # load in the compound structures
        compound_structures = pd.read_sql('compound_structures', self.pharos_engine)
        # load in the compound properties
        compound_properties = pd.read_sql('compound_properties', self.pharos_engine)
        # load in the compounds
        compounds = pd.read_sql('compounds', self.pharos_engine)
        # merge the tables together
        compounds_full = compounds.merge(
            compound_structures.rename(columns={'id': 'structure_id'}), how='inner', on='CID'
        ).merge(
            compound_properties, how='inner', left_on='id', right_on='compound_id'
        )
        # load in the chief compounds
        chief_compounds = pd.read_csv(os.path.join(self.out_path, 'chief_compounds.csv'))
        # load in the bad compounds
        bad_compounds = pd.read_sql(
            sqla.text(
                "SELECT compound_id FROM compound_validations WHERE quality_control = 'bad'"
            ),
            self.pharos_engine
        )
        # filter out the bad compounds from the full compounds
        compounds_filt = compounds_full[~compounds_full['CID'].isin(bad_compounds['compound_id'])].copy()
        # merge the chief compounds with CIDs and properties
        chief_compounds = chief_compounds.merge(
            compounds_filt[['INCHIKEY', 'CID', 'mw_freebase']], how='inner', left_on='standard_inchi_key', right_on='INCHIKEY'
        ).rename(columns={'canonical_smiles': 'SMILES'})
        # get the candidate chiefs
        matches_df = processing.get_candidate_chiefs(compounds_filt, chief_compounds)
        # write out the matches
        matches_df.to_csv(os.path.join(self.out_path, 'candidate_chief_compound_matches.csv'), index=False)


    def get_chief_target_ligand_counts(self, rerun=False):
        if not rerun and os.path.exists(os.path.join(self.out_path, 'chief_target_ligand_counts.csv')):
            print("Skipping step: ", sys._getframe(0).f_code.co_name)
            return
        # load in the compound target associations
        compound_target_associations = pd.read_csv(os.path.join(self.out_path, 'chief_compound_target_associations.csv'))
         # now get the distinct compound counts for each target
        target_ligand_counts = (
            compound_target_associations.groupby('target_name')['standard_inchi_key']
            .nunique().reset_index()
            .sort_values(by='standard_inchi_key', ascending=False)
        ).rename(columns={
            'standard_inchi_key': 'Number of Compounds',
            'target_name': 'Target Name'
        })
        # write out the data
        target_ligand_counts.to_csv(os.path.join(self.out_path, 'chief_target_ligand_counts.csv'), index=False)


    def analyze_top_protein_families_for_chiefs(self, rerun=False):
        if not rerun and os.path.exists(os.path.join(self.out_path, 'pharos_chief_top_protein_fams.png')):
            print("Skipping step: ", sys._getframe(0).f_code.co_name)
            return
        # load in the compound target associations
        compound_target_associations = pd.read_csv(os.path.join(self.out_path, 'chief_compound_target_associations.csv'))
        # now group by and sum the compound counts by protein family
        protein_family_frequencies = compound_target_associations.groupby('class_level2')['standard_inchi_key'].nunique().reset_index().rename(columns={
            'standard_inchi_key': 'Number of Compounds',
            'class_level2': 'protein_family'
        })
        # now sort by number of compounds and create horizontal bar plot
        fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
        protein_family_frequencies.sort_values(
            by='Number of Compounds'
        ).tail(10).plot(
            kind='barh', x='protein_family', 
            y='Number of Compounds', ax=ax,
            ylabel='Protein Family'
        )
        ax.grid(zorder=0, axis='x')
        for patch in ax.patches:
            patch.set_zorder(3)
        ax.legend(loc='lower right')
        plt.tight_layout()
        plt.savefig(
            os.path.join(self.out_path, 'pharos_chief_top_protein_fams.png'), 
            dpi=300
        )
        # also save as an svg
        plt.savefig(
            os.path.join(self.out_path, 'pharos_chief_top_protein_fams.svg'),
            format='svg',
            bbox_inches='tight'
        )

    
    def analyze_top_targets_for_chiefs(self, rerun=False):
        if not rerun and os.path.exists(os.path.join(self.out_path, 'pharos_chief_target_rankings.png')):
            print("Skipping step: ", sys._getframe(0).f_code.co_name)
            return
        # load in the target frequency dataframe
        target_frequency_df = pd.read_csv(
            os.path.join(self.out_path, 'chief_target_ligand_counts.csv')
        )
        # now load in the gene symbols
        target_gene_symbols = pd.read_sql(
            sqla.text(
                "SELECT DISTINCT target_id, synonym FROM protein_target_synonyms " +
                "WHERE syn_type = 'GENE_SYMBOL'"
            ),
            self.pharos_engine
        ).rename(columns={'synonym': 'component_synonym'})
        # load in the protein targets
        protein_targets = pd.read_sql('protein_targets', self.pharos_engine)
        # merge in the target names and gene symbols
        target_frequency_syn = target_frequency_df.merge(
            protein_targets[['id', 'target_name']], left_on='Target Name', right_on='target_name', how='inner'
        ).merge(
            target_gene_symbols, left_on='id', right_on='target_id', how='inner'
        ).drop_duplicates(subset=['Target Name'])
        # Split the dataframe into two halves
        half_length = len(target_frequency_syn) // 2
        first_half = target_frequency_syn.sort_values(by='Number of Compounds', ascending=False)[:half_length]
        second_half = target_frequency_syn.sort_values(by='Number of Compounds', ascending=False)[half_length:]
        # Create subplots
        width = 16
        _, axes = plt.subplots(2, 1, figsize=(width, width*10/25), dpi=300)

        # Plot first half
        first_half.plot(
            kind='bar', x='component_synonym', y='Number of Compounds', ax=axes[0],
            xlabel='', stacked=True, legend=False
        )

        # Plot second half
        second_half.plot(
            kind='bar', x='component_synonym', y='Number of Compounds', ax=axes[1],
            xlabel='Protein', stacked=True, legend=False
        )

        # make sure the plots use the same y-axis
        axes[1].set_ylim(axes[0].get_ylim())

        # Set the x-tick label sizes to a bigger size
        axes[0].tick_params(axis='x', labelsize=12)
        axes[1].tick_params(axis='x', labelsize=12)
        axes[1].set_xlabel('Protein', fontsize=14)
        axes[0].tick_params(axis='y', labelsize=14)
        axes[1].tick_params(axis='y', labelsize=14)

        # set the y-ticks to be increments of 10
        axes[0].set_yticks(range(0, 50, 10))
        axes[1].set_yticks(range(0, 50, 10))

        # add in the y-axis gridlines
        axes[0].grid(axis='y', zorder=0)
        axes[1].grid(axis='y', zorder=0)

        # set bars to be above gridlines
        for ax in axes:
            for patch in ax.patches:
                patch.set_zorder(3)


        plt.tight_layout()
        plt.savefig(
            os.path.join(self.out_path, 'pharos_chief_target_rankings.png'), 
            dpi=300
        )
        # also save as an svg file
        plt.savefig(
            os.path.join(self.out_path, 'pharos_chief_target_rankings.svg'),
            format='svg',
            bbox_inches='tight'
        )


    def plot_compound_comparisons(self, rerun=False):
        if not rerun and os.path.exists(os.path.join(self.out_path, 'chief_vs_non-chief_lipinski_agg.png')):
            print("Skipping step: ", sys._getframe(0).f_code.co_name)
            return
        # load in the compounds
        compounds = pd.read_sql('compounds', self.pharos_engine)
        # load in the compound structures
        compound_structures = pd.read_sql('compound_structures', self.pharos_engine)
        # load in the compound properties
        compound_properties = pd.read_sql('compound_properties', self.pharos_engine)
        # load in the bad compounds
        bad_compounds = pd.read_sql(
            sqla.text(
                "SELECT * FROM compound_validations WHERE quality_control = 'bad'"
            ),
            self.pharos_engine
        )
        # merge the tables together
        compounds_full = compounds.merge(
            compound_structures.rename(columns={'id': 'structure_id'}), how='inner', on='CID'
        ).merge(
            compound_properties, how='inner', left_on='id', right_on='compound_id'
        )
        # load in the chief compounds
        chief_compounds = pd.read_csv(os.path.join(self.out_path, 'chief_compounds.csv'))
        # load in the chief matches
        chief_matches = pd.read_csv(os.path.join(self.out_path, 'candidate_chief_compound_matches.csv'))
        # get the full chief compounds
        chief_compounds_full = compounds_full[compounds_full['INCHIKEY'].isin(chief_compounds['standard_inchi_key'])]
        # get the full chief matches
        chief_matches_full = compounds_full[compounds_full['CID'].isin(chief_matches['query_CID'])]
        # now get the non_chiefs
        non_chiefs = compounds_full[
            ~compounds_full['CID'].isin(chief_compounds_full['CID']) &
            ~compounds_full['id'].isin(
                bad_compounds['compound_id']
            ) &
            ~compounds_full['CID'].isin(
                chief_matches_full['CID']
            )
        ]
        # now get the comparison plots
        plotting.compare_compound_sets(
            [chief_compounds_full, non_chiefs, chief_matches_full],
            ['chief', 'non-chief', 'candidate-chief'],
            ['np_likeness_score', 'qed_weighted', 'alogp', 'mw_freebase'],
            self.out_path
        )

        # also get the desirable fractions for the chief vs non-chief vs candidate groups
        desirable_fractions = processing.get_desirable_fractions(
            [chief_compounds_full, non_chiefs, chief_matches_full],
            ['chief', 'non-chief', 'candidate-chief'],
            ['np_likeness_score', 'qed_weighted', 'alogp', 'mw_freebase'],
            [(0.5, 2.5), (0.4, 0.7), (1, 5), (200, 500)]
        )

        with open(os.path.join(self.out_path, 'desirable_fractions_chief_vs_non_chief_vs_candidate.json'), 'w') as f:
            json.dump(desirable_fractions, f, indent=4)

        # also generate the plots just comparing chiefs and non-chiefs
        non_chiefs = compounds_full[
            ~compounds_full['CID'].isin(chief_compounds_full['CID']) &
            ~compounds_full['id'].isin(
                bad_compounds['compound_id']
            )
        ]
        plotting.compare_compound_sets(
            [chief_compounds_full, non_chiefs],
            ['chief', 'non-chief'],
            ['np_likeness_score', 'qed_weighted', 'alogp', 'mw_freebase'],
            self.out_path
        )

        # get the desirable fractions for the different compound properties
        desirable_fractions = processing.get_desirable_fractions(
            [chief_compounds_full, non_chiefs],
            ['chief', 'non-chief'],
            ['np_likeness_score', 'qed_weighted', 'alogp', 'mw_freebase'],
            [(0.5, 2.5), (0.4, 0.7), (1, 5), (200, 500)]
        )

        with open(os.path.join(self.out_path, 'desirable_fractions_chief_vs_non_chief.json'), 'w') as f:
            json.dump(desirable_fractions, f, indent=4)

    
    def generate_sunburst_plots_for_chief_txm_associations(self, rerun=False):
        if not rerun and os.path.exists(os.path.join(self.out_path, 'target_ligand_distributions_TCM.png')):
            print("Skipping step: ", sys._getframe(0).f_code.co_name)
            return
        # first load in the chief compound target associations
        chief_mappings = pd.read_csv(os.path.join(self.out_path, 'chief_compound_target_associations.csv'))
        # now load in the target gene symbols
        target_gene_symbols = pd.read_sql(
            sqla.text(
                "SELECT target_id, synonym AS gene_symbol " +
                "FROM protein_target_synonyms " +
                "WHERE syn_type = 'GENE_SYMBOL'"
            ),
            self.pharos_engine
        ).rename(columns={'synonym': 'component_synonym'})
        # now get the txm to species mappings
        species_txms = extraction.extract_txm_to_species_mappings(self.pharos_engine)
        # now get the txm to species mapping dictionary
        txm_species_map = {
            txm: species_txms[species_txms['TXMCleaned'] == txm]['Species'].unique()
            for txm in species_txms['TXMCleaned'].unique()
        }
        # load in mappings for inchis to cids
        inchis_to_cids = pd.read_sql(
            sqla.text("SELECT DISTINCT INCHIKEY, CID FROM compound_structures"),
            self.pharos_engine
        )
        # now merge the cids into the chief mappings
        chief_mappings_cid = chief_mappings.merge(
            inchis_to_cids, how='inner', left_on='standard_inchi_key', right_on='INCHIKEY'
        )
        # now extract the species to cid mappings
        species_cids = extraction.extract_species_cid_mappings(self.pharos_engine)
        # get the mapping from txms to chief compounds
        txm_chief_map = {
            txm: plotting.get_chief_mappings_for_species_set(
                txm_species_map[txm], species_cids, chief_mappings_cid
            )
            for txm in txm_species_map
        }
        # now get the target ligand association dfs for the txm mappings
        txm_chief_target_ligands = {
            txm: mapping[[
                'target_name', 'standard_inchi_key'
            ]].drop_duplicates().rename(columns={
                'target_name': 'Target', 
                'standard_inchi_key': 'Compound'
            }).reset_index(drop=True)
                
            for txm, mapping in txm_chief_map.items()
        }
        # now get the distinct targets
        distinct_targets = pd.concat([
            df['Target'] for df in txm_chief_target_ligands.values()
        ]).unique()
        # now create the TXM ligand target distribution plots
        txm_frequency_mappings = {}
        figs = {}
        # extract the target gene symbols
        target_gene_symbols = extraction.extract_pharos_target_gene_symbols(self.pharos_engine)
        # extract the unique chief targets from the mappings
        chief_targets = chief_mappings[[
            'target_name', 'target_id', 'protein_class_id' , 'protein_class_name', 'class_level2', 'class_level3', 'class_level4'
        ]].drop_duplicates()
        # get mappings from target class pref_names to shortnames
        target_classnames_to_shortnames = processing.get_chembl_target_classnames_to_shortnames(self.config_obj)
        for txm, mappings in txm_chief_target_ligands.items():
            # get the figure and the frequencies
            fig, frequencies_df = plotting.get_sunburst_plot_for_chief_mappings(
                mappings, distinct_targets,
                chief_targets, target_classnames_to_shortnames,
                target_gene_symbols,
                title = f'{self.__class__.TXM_NAME_MAPPINGS[txm]}'
            )
            # add the frequencies to the dictionary
            txm_frequency_mappings[txm] = frequencies_df
            # add the figure to the dictionary
            figs[txm] = fig
            # write the figure to a png
            fig.write_image(os.path.join(self.out_path, f'target_ligand_distributions_{txm}.png'), scale=3)
            # also write out as an svg
            fig.write_image(os.path.join(self.out_path, f'target_ligand_distributions_{txm}.svg'), format='svg', scale=3)
            # write out the frequency mappings to dataframes
            frequencies_df.to_csv(
                os.path.join(self.out_path, f"target_ligand_frequencies_{txm}.csv"), 
                index=False
            )


    def run_txm_similarity_analysis(self, rerun=False):
        if not rerun and os.path.exists(os.path.join(self.out_path, 'txm_species_similarity.png')):
            print("Skipping step: ", sys._getframe(0).f_code.co_name)
            return
        # first load in the species txm mappings
        species_txms = extraction.extract_txm_to_species_mappings(self.pharos_engine)
        # now load in the plant species from the pharos database
        plant_species = pd.read_sql(
            sqla.text("SELECT species_name AS Species FROM species WHERE is_plant"),
            self.pharos_engine
        )
        # now filter the species txms to only include plant species
        species_txms_plant = species_txms[species_txms['Species'].isin(plant_species['Species'])]
        # replace the TXM acronyms with the full names
        species_txms_plant = species_txms_plant.rename(columns={'TXMCleaned': 'TXMAcronym'}).assign(
            TXMCleaned=lambda x: x['TXMAcronym'].map(self.__class__.TXM_NAME_MAPPINGS)
        )

        ### SPECIES SIMILARITY ANALYSIS AND HEATMAP ###
        # now get the species based similarities
        similarity_df = processing.get_txm_species_similarities(species_txms_plant, utils.overlap_coefficient)
        # get the heatmap chart for the similarity df
        fig, _ = plotting.get_heatmap_chart_for_similarities(similarity_df, title='Species Similarity')
        # save the figure to the output path
        fig.savefig(
            os.path.join(
                self.out_path, 
                'txm_species_similarity.png'
            ), 
            dpi=300
        )

        ### CHIEF COMPOUND SIMILARITY ANALYSIS AND HEATMAP ###
        print("Getting chief compound similarity heatmap...")
        # load in the species cid mappings
        species_cids = extraction.extract_species_cid_mappings(self.pharos_engine)
        # now load in the chief compounds
        chief_compounds = pd.read_csv(os.path.join(self.out_path, 'chief_compounds.csv'))
        # now load in the CID INCHIKEY mappings from pharos
        inchis_to_cids = pd.read_sql(
            sqla.text("SELECT DISTINCT INCHIKEY, CID FROM compound_structures"),
            self.pharos_engine
        )
        # merge the cids into the chief compounds
        chief_compounds_cid = chief_compounds.merge(
            inchis_to_cids, how='inner', left_on='standard_inchi_key', right_on='INCHIKEY'
        )
        # now merge the species cids with the chief compounds to map to INCHIKEYs
        species_chief_inchikeys = species_cids.merge(
            chief_compounds_cid[['CID', 'INCHIKEY']], how='inner', on='CID'
        )
        # now merge the species txms with the species chief inchikeys
        txm_chief_compounds = species_txms_plant.merge(
            species_chief_inchikeys, how='inner', on='Species'
        )[['TXMCleaned', 'INCHIKEY']].drop_duplicates()
        # now get the chief compound based similarity matrix
        compound_similarity_df = processing.get_txm_chief_compound_similarity(
            txm_chief_compounds, utils.jaccard_similarity
        )
        # get the heatmap chart for the similarity df
        fig, _ = plotting.get_heatmap_chart_for_similarities(compound_similarity_df, title='Chief Compound Similarity')
        # save the figure to the output path
        fig.savefig(
            os.path.join(
                self.out_path, 
                'txm_chief_compound_similarity.png'
            ), 
            dpi=300
        )

        ### CHIEF CONTAINING SPECIES SIMILARITY ANALYSIS AND HEATMAP ###
        print("Getting chief containing species similarity heatmap...")
        # filter down the species txms to only include those with chief compounds
        species_txms_plant_chief = species_txms_plant[
            species_txms_plant['Species'].isin(species_chief_inchikeys['Species'])
        ]
        # now get the chief species based similarities
        chief_species_similarity_df = processing.get_txm_species_similarities(
            species_txms_plant_chief, utils.overlap_coefficient
        )
        # now plot the heatmap for the chief species similarities
        fig, _ = plotting.get_heatmap_chart_for_similarities(chief_species_similarity_df, title='Chief Containing Species Similarity')
        # save the figure to the output path
        fig.savefig(
            os.path.join(
                self.out_path, 
                'txm_chief_species_similarity.png'
            ), 
            dpi=300
        )

        ### CHIEF TARGET DISTRIBUTION SIMILARITY ANALYSIS AND HEATMAP ###
        # get teh target count dfs for the txms
        txm_target_counts = {
            self.__class__.TXM_NAME_MAPPINGS[txm]: pd.read_csv(
                os.path.join(self.out_path, f"target_ligand_frequencies_{txm}.csv")
            )
            for txm in species_txms_plant['TXMAcronym'].sort_values().unique()
        }
        # assign target proportions to each dataframe
        for txm, df in txm_target_counts.items():
            # filter the txm chief compounds to only include those for the current txm
            txm_chief_compounds_filt = txm_chief_compounds[
                txm_chief_compounds['TXMCleaned'] == txm
            ]
            txm_target_counts[txm] = df.assign(
                target_proportion=lambda x: x['Number of Compounds'] / txm_chief_compounds_filt['INCHIKEY'].nunique()
            )
        # now get the target distribution similarity matrix
        target_sims_df = processing.get_txm_chief_distribution_similarity(
            txm_target_counts, utils.fuzzy_jaccard_similarity
        )
        # now plot the heatmap for the target distribution similarities
        fig, _ = plotting.get_heatmap_chart_for_similarities(
            target_sims_df, title='Chief Target Distribution Similarity'
        )
        # save the figure
        fig.savefig(
            os.path.join(
                self.out_path, 
                'txm_target_distribution_similarity.png'
            ), 
            dpi=300
        )

        ### AFFINITY WEIGHTED CHIEF TARGET SIMILARITY ANALYSIS AND HEATMAP ###
        print("Getting affinity weighted chief target similarity heatmap...")
        # load in the chief associations
        chief_associations = pd.read_csv(
            os.path.join(self.out_path, 'chief_compound_target_associations.csv')
        )
        # now map the txm chief compounds to the chief associations on INCHIKEY
        txm_target_associations = txm_chief_compounds.merge(
            chief_associations[['standard_inchi_key', 'target_name', 'standard_value']],
            left_on='INCHIKEY', right_on='standard_inchi_key', how='inner'
        )
        # now add a molar affinity column to the associations
        txm_target_associations['molar_affinity'] = txm_target_associations['standard_value'] / 1e9
        # now group by TXM and target_name and get the median molar affinity
        txm_target_affinities = txm_target_associations.groupby([
            'TXMCleaned', 'target_name'
        ])['molar_affinity'].median().reset_index()
        # now compute the pChEMBL values based on the molar affinity
        txm_target_affinities['pChEMBL'] = -np.log10(txm_target_affinities['molar_affinity'])
        # construct a TXM to target affinity matrix
        txm_target_affinity_matrix = txm_target_affinities.pivot(
            index='TXMCleaned', columns='target_name', values='pChEMBL'
        ).sort_index().fillna(0)
        # now get the target affinity based similarities
        target_affinity_similarity_df = processing.get_txm_chief_affinity_similarity(
            txm_target_affinity_matrix, utils.fuzzy_jaccard_similarity, normalize=False
        )
        # now get the heatmap chart
        fig, _ = plotting.get_heatmap_chart_for_similarities(
            target_affinity_similarity_df,
            title="Chief Target Affinity Similarity"
        )
        # save the figure
        fig.savefig(
            os.path.join(
                self.out_path,
                'txm_target_affinity_similarity.png'
            ),
            dpi=300
        )

        ### ESTIMATED P-VALUES FOR SPECIES SIMILARITIES ###
        print("Getting estimated p-values for species similarities...")
        # get the txm set vectors for the species
        txm_species_set_vectors, _ = processing.get_txm_set_vectors(species_txms_plant, 'TXMCleaned', 'Species')
        # now get estimated p-values for the species similarities
        probs_df_specs, simulated_spec = processing.get_probabilities_df(
            similarity_df,
            lambda: processing.generate_synthetic_txm_binomial(
                sampling_rates=txm_species_set_vectors.sum(axis=1)/txm_species_set_vectors.shape[1],
                vector_size=txm_species_set_vectors.shape[1]
            ),
            utils.overlap_coefficient,
            method='two', fdr_correction=True,
            sim_rounds=10_000
        )
        # now plot the heatmap
        fig, _ = plotting.get_heatmap_chart_for_pvalues(probs_df_specs, 'P-Values for Species Similarity')
        fig.savefig(
            os.path.join(
                self.out_path,
                'txm_species_similarity_pvalues.png'
            ),
            dpi=300
        )
    
        ### ESTIMATED P-VALUES FOR CHIEF SPECIES SIMILARITIES ###
        print("Getting estimated p-values for chief species similarities...")
        txm_chief_species_set_vectors, _ = processing.get_txm_set_vectors(species_txms_plant_chief, 'TXMCleaned', 'Species')
        # now get estimated p-values for the species similarities
        probs_df_chief_specs, simulated_chief_spec = processing.get_probabilities_df(
            chief_species_similarity_df,
            lambda: processing.generate_synthetic_txm_binomial(
                sampling_rates=txm_chief_species_set_vectors.sum(axis=1)/txm_chief_species_set_vectors.shape[1],
                vector_size=txm_chief_species_set_vectors.shape[1]
            ),
            utils.overlap_coefficient,
            method='two', fdr_correction=True,
            sim_rounds=10_000
        )
        # get the heatmap chart for the p-values
        fig, _ = plotting.get_heatmap_chart_for_pvalues(
            probs_df_chief_specs, 'P-Values for Chief Species Similarity'
        )
        fig.savefig(
            os.path.join(
                self.out_path,
                'txm_chief_species_similarity_pvalues.png'
            ),
            dpi=300
        )

        ### ESTIMATED P-VALUES FOR CHIEF COMPOUND SIMILARITIES ###
        print("Getting estimated p-values for chief compound similarities...")
        txm_chief_compound_set_vectors, _ = processing.get_txm_set_vectors(
            txm_chief_compounds, 'TXMCleaned', 'INCHIKEY'
        )
        # get the estimated p-values for the chief compound similarities
        probs_df_chief_compounds, simulated_compound_sims = processing.get_probabilities_df(
            compound_similarity_df,
            lambda: processing.generate_synthetic_txm_binomial(
                sampling_rates=txm_chief_compound_set_vectors.sum(axis=1)/txm_chief_compound_set_vectors.shape[1],
                vector_size=txm_chief_compound_set_vectors.shape[1]
            ),
            utils.jaccard_similarity,
            method='two', fdr_correction=True
        )
        # get the heatmap chart for the p-values
        fig, _ = plotting.get_heatmap_chart_for_pvalues(
            probs_df_chief_compounds, 
            'P-Values for Chief Compound Similarity'
        )
        fig.savefig(
            os.path.join(
                self.out_path,
                'txm_chief_compound_similarity_pvalues.png'
            ),
            dpi=300
        )

        ### ESTIMATED P-VALUES FOR CHIEF TARGET DISTRIBUTION SIMILARITIES ###
        print("Getting estimated p-values for chief target distribution similarities...")
        probs_df_target_distribution, simulated_target_dist_sims = processing.get_probabilities_df(
            target_sims_df,
            processing.get_txm_target_distribution_synth_generator(
                txm_chief_compounds, chief_associations, txm_target_counts
            ),
            utils.fuzzy_jaccard_similarity,
            method='two', fdr_correction=True,
            sim_rounds=10_000
        )
        # get the heatmap chart for the p-values
        fig, _ = plotting.get_heatmap_chart_for_pvalues(
            probs_df_target_distribution,
            'P-Values for Chief Target Distribution Similarity'
        )
        fig.savefig(
            os.path.join(
                self.out_path,
                'txm_target_distribution_similarity_pvalues.png'
            ),
            dpi=300
        )

        ### ESTIMATED P-VALUES FOR CHIEF TARGET AFFINITY SIMILARITIES ###
        print("Getting estimated p-values for chief target affinity similarities...")
        probs_df_target_affinity, simulated_txm_target_affinity_sims = processing.get_probabilities_df(
            target_affinity_similarity_df,
            processing.get_txm_target_affinity_synth_generator(
                txm_chief_compounds, chief_associations, txm_target_affinity_matrix
            ),
            utils.fuzzy_jaccard_similarity,
            method='two', fdr_correction=True,
            sim_rounds=10_000
        )
        # get the heatmap chart for the p-values
        fig, _ = plotting.get_heatmap_chart_for_pvalues(
            probs_df_target_affinity,
            'P-Values for Chief Target Affinity Similarity'
        )
        fig.savefig(
            os.path.join(
                self.out_path,
                'txm_target_affinity_similarity_pvalues.png'
            ),
            dpi=300
        )

        print("Getting similarity histograms...")
        # now get the simulated similarity histograms
        fig, _ = plotting.plot_simulated_similarity_histogram(
            simulated_spec, similarity_df, 0.5, title='Simulated Null Species Similarity Distribution',
            xlabel='Similarity (Overlap Coefficient)'
        )
        fig.savefig(
            os.path.join(
                self.out_path, 
                'txm_species_similarity_histogram.png'
            ), 
            dpi=300
        )
        # get the chief species similarity histogram
        fig, _ = plotting.plot_simulated_similarity_histogram(
            simulated_chief_spec, chief_species_similarity_df, 0.75, 
            700, 'Simulated Null Chief Species Similarity Distribution',
            xlabel='Similarity (Overlap Coefficient)'
        )  
        fig.savefig(
            os.path.join(
                self.out_path, 
                'txm_chief_species_similarity_histogram.png'
            ), 
            dpi=300
        )
        # get the chief compounds similarity histogram
        fig, _ = plotting.plot_simulated_similarity_histogram(
            simulated_compound_sims, compound_similarity_df, 0.85, 
            700, 'Simulated Null Chief Compound Similarity Distribution',
            xlabel='Similarity (Jaccard)'
        )
        fig.savefig(
            os.path.join(
                self.out_path, 
                'txm_chief_compound_similarity_histogram.png'
            ), 
            dpi=300
        )
        # get the chief target distribution similarity histogram
        fig, _ = plotting.plot_simulated_similarity_histogram(
            simulated_target_dist_sims, 
            target_sims_df, 
            label_threshold=0.9, yoffset=700,
            xlim_low=0.5,
            title='Simulated Null Chief Target Distribution Similarity Distribution',
            xlabel='Similarity (Weighted Jaccard)'
        )
        fig.savefig(
            os.path.join(
                self.out_path, 
                'txm_target_distribution_similarity_histogram.png'
            ), 
            dpi=300
        )
        # get the chief target affinity similarity histogram
        fig, _ = plotting.plot_simulated_similarity_histogram(
            simulated_txm_target_affinity_sims, target_affinity_similarity_df, 0.95, 
            700, 'Simulated Null Chief Target Affinity Similarity Distribution',
            xlabel='Similarity (Weighted Jaccard)',
            xlim_low=0.6
        )
        fig.savefig(
            os.path.join(
                self.out_path, 
                'txm_target_affinity_similarity_histogram.png'
            ), 
            dpi=300
        )

    def build_pipeline(self):
        super().build_pipeline()
        self.steps.append(PipelineStep("Get Chief Compound Target Associations", self.get_chief_associations))
        self.steps.append(PipelineStep("Extract Chief Compounds from Associations", self.extract_chief_compounds_from_associations))
        self.steps.append(PipelineStep("Get Candidate Chief Compound Matches", self.get_candidate_chief_compound_matches))
        self.steps.append(PipelineStep("Get Chief Target Ligand Counts", self.get_chief_target_ligand_counts))
        self.steps.append(PipelineStep("Analyze Top Protein Families for Chiefs", self.analyze_top_protein_families_for_chiefs))
        self.steps.append(PipelineStep("Analyze Top Targets for Chiefs", self.analyze_top_targets_for_chiefs))
        self.steps.append(PipelineStep("Plot Compound Comparisons", self.plot_compound_comparisons))
        self.steps.append(PipelineStep(
            "Generate Sunburst Plots for Chief TXM Associations", 
            self.generate_sunburst_plots_for_chief_txm_associations
        ))
        self.steps.append(PipelineStep(
            "Run TXM Similarity Analysis", 
            self.run_txm_similarity_analysis
        ))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Pharos Chief Paper Figures Pipeline")
    parser.add_argument(
        '--config', 
        type=str, 
        default='./config/config.ini', 
        help='Path to the config file'
    )
    parser.add_argument(
        '--rerun_all',
        action='store_true',
        help='Rerun all steps in the pipeline'
    )
    parser.add_argument(
        '--rerun_steps',
        type=int,
        nargs='+',
        default=[],
        help='List of steps to rerun'
    )
    args = parser.parse_args()
    pipeline = PharosChiefPaperFiguresPipeline("Pharos Chief Paper Figures Pipeline", args.config)
    # set global font sizes
    sns.set_theme(context="notebook", font_scale=1.15, style='white') 
    pipeline.run_pipeline(rerun_all=args.rerun_all, rerun_steps=args.rerun_steps)
