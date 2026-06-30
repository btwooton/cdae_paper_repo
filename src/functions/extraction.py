import pandas as pd
import sqlalchemy as sqla

def extract_plant_species_inchikey_mappings_from_pharos(conn):
    sql_string = sqla.text(
        "SELECT species.species_name AS Species, compound_structures.INCHIKEY AS INCHIKEY " +
        "FROM species, compounds, rel_species_compound, compound_validations, compound_structures " +
        "WHERE species.is_plant " +
        "AND compound_validations.quality_control = 'good' " +
        "AND compounds.id = compound_validations.compound_id " +
        "AND compounds.id = rel_species_compound.compound_id " +
        "AND species.id = rel_species_compound.species_id " +
        "AND compounds.CID = compound_structures.CID"
    )
    results_df = pd.read_sql(
        sql=sql_string,
        con=conn
    ).drop_duplicates()
    return results_df


def extract_plant_species_cid_mappings_from_pharos(conn):
    sql_string = sqla.text(
        "SELECT species.species_name AS Species, compounds.CID AS CID " +
        "FROM species, compounds, rel_species_compound, compound_validations " +
        "WHERE species.is_plant " +
        "AND compound_validations.quality_control = 'good' " +
        "AND compounds.id = compound_validations.compound_id " +
        "AND compounds.id = rel_species_compound.compound_id " +
        "AND species.id = rel_species_compound.species_id "
    )
    results_df = pd.read_sql(
        sql=sql_string,
        con=conn
    ).drop_duplicates()
    return results_df


def extract_compound_target_associations_from_pharos(engine):
    # first load in the high affinity relationships from the rel_compound_protein_target table
    sql_string = sqla.text(
        "SELECT compound_id, target_id, standard_value " +
        "FROM rel_compound_protein_target " +
        #"GROUP BY compound_id, target_id " +
        #"HAVING avg_affinity <= 10000"
        "WHERE standard_value <= 10000"
    )
    rel_compound_protein_target = pd.read_sql(
        sql_string,
        engine
    )
    # now load in the compounds table
    compounds = pd.read_sql('compounds', engine)
    # now load in the compound structures table
    compound_structures = pd.read_sql('compound_structures', engine)
    # now load in the protein targets table
    protein_targets = pd.read_sql('protein_targets', engine)
    # now load in the target gene symbols
    target_gene_symbols = pd.read_sql(
        sqla.text(
            "SELECT target_id, synonym AS gene_symbol " +
            "FROM protein_target_synonyms " +
            "WHERE syn_type = 'GENE_SYMBOL'"
        ),
        engine
    )
    # now load in the protein target classifications
    protein_target_classifications = pd.read_sql(
        'protein_target_classifications',
        engine
    )
    # now get the final results table
    results_df = rel_compound_protein_target.merge(
        compounds,
        left_on='compound_id',
        right_on='id',
        how='inner'
    ).merge(
        compound_structures,
        on='CID',
        how='inner'
    ).merge(
        protein_targets,
        left_on='target_id',
        right_on='id',
        how='inner'
    ).merge(
        target_gene_symbols,
        on='target_id',
        how='inner'
    ).merge(
        protein_target_classifications,
        on='target_id',
        how='inner'
    )[[
        'INCHIKEY', 'SMILES', 'target_name', 'standard_value', 
        'uniprot_id', 'sequence', *protein_target_classifications.columns
    ]].drop(columns=['target_id']).rename(columns={
        'uniprot_id': 'target_id', 
        'INCHIKEY': 'standard_inchi_key', 
        'SMILES': 'canonical_smiles'
    })
    return results_df


def map_identifier_to_cleaned_txm(identifier):
    if 'Japan' in identifier or 'japan' in identifier:
        return 'TJM'
    elif 'Korea' in identifier or 'korea' in identifier:
        return 'TKM'
    elif 'China' in identifier or 'china' in identifier:
        return 'TCM'
    elif 'India' in identifier or 'india' in identifier:
        return 'TIM'
    elif identifier == 'TM_Africa':
        return 'TAM'
    elif identifier == 'TM_Americas':
        return 'TRM'
    else:
        return 'TXM_Other'


def extract_txm_to_species_mappings(engine):
    # first get direct TXM to species mappings
    direct_mappings = pd.read_sql(
        sqla.text(
            "SELECT txms.TXM as TXM, species.species_name as Species " +
            "FROM species, txms, rel_txm_species "
            "WHERE species.id = rel_txm_species.species_id " +
            "AND txms.id = rel_txm_species.txm_id"
        ),
        engine
    )
    # now get the indirect mappings that pass through countries and formulas
    indirect_mappings = pd.read_sql(
        sqla.text(
            "SELECT txms.TXM as TXM, species.species_name as Species " +
            "FROM species, txms, rel_txm_country, rel_country_formula, rel_formula_species "
            "WHERE species.id = rel_formula_species.species_id " +
            "AND txms.id = rel_txm_country.txm_id " +
            "AND rel_txm_country.country_id = rel_country_formula.country_id " +
            "AND rel_country_formula.formula_id = rel_formula_species.formula_id"
        ),
        engine
    )
    # now combine the two together and drop duplicates
    txms_to_species = pd.concat([direct_mappings, indirect_mappings]).drop_duplicates()
    # now we also need to get country to species mappings
    country_to_species = pd.read_sql(
        sqla.text(
            "SELECT countries.Country as Country, species.species_name as Species " +
            "FROM species, countries, rel_country_formula, rel_formula_species " +
            "WHERE species.id = rel_formula_species.species_id " +
            "AND countries.id = rel_country_formula.country_id " +
            "AND rel_country_formula.formula_id = rel_formula_species.formula_id "
        ),
        engine
    ).drop_duplicates()
    # we also need to get the direct country to species mappings
    country_to_species_direct = pd.read_sql(
        sqla.text(
            "SELECT countries.Country as Country, species.species_name as Species " +
            "FROM species, countries, rel_country_species " +
            "WHERE species.id = rel_country_species.species_id " +
            "AND countries.id = rel_country_species.country_id " 
        ),
        engine
    ).drop_duplicates()
    # now combine the two sets of mappings
    country_to_species_combined = pd.concat([country_to_species, country_to_species_direct]).drop_duplicates()
    # first clean the country to species mappings
    country_to_species_cleaned = country_to_species_combined.assign(
        TXMCleaned=lambda x: x['Country'].map(map_identifier_to_cleaned_txm)
    )
    country_to_species_final = country_to_species_cleaned[country_to_species_cleaned['TXMCleaned'] != 'TXM_Other']
    # now clean to txm to species mappings
    txms_to_species_cleaned = txms_to_species.assign(
        TXMCleaned=lambda x: x['TXM'].map(map_identifier_to_cleaned_txm)
    )
    txms_to_species_final = txms_to_species_cleaned[txms_to_species_cleaned['TXMCleaned'] != 'TXM_Other']
    # now combine the two sets of mappings
    final_mappings = pd.concat([
        country_to_species_final[['TXMCleaned', 'Species']],
        txms_to_species_final[['TXMCleaned', 'Species']]
    ]).drop_duplicates()
    return final_mappings


def extract_species_cid_mappings(engine):
    # first get the species to compound relationships
    species_to_compound = pd.read_sql(
        sqla.text(
            "SELECT species.species_name AS Species, compounds.CID AS CID " +
            "FROM species, compounds, rel_species_compound " +
            "WHERE compounds.id = rel_species_compound.compound_id " +
            "AND species.id = rel_species_compound.species_id"
        ),
        engine
    )
    return species_to_compound


def extract_pharos_target_gene_symbols(engine):
    # get the mappings from target uniprot ids to gene symbols
    target_gene_symbols = pd.read_sql(
        sqla.text(
            "SELECT protein_targets.uniprot_id as target_id, protein_target_synonyms.synonym AS component_synonym " +
            "FROM protein_target_synonyms, protein_targets  " +
            "WHERE syn_type = 'GENE_SYMBOL' " +
            "AND protein_targets.id = protein_target_synonyms.target_id"
        ),
        engine
    )
    return target_gene_symbols


