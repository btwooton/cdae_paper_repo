import pandas as pd
import sqlalchemy as sqla

class BasePipeline():
    def __init__(self, name, config):
        self.name = name
        self.config = config
        self.build_pipeline()


    def build_pipeline(self):
        self.steps = []


    def table_exists(self, table_name, engine):
        return pd.read_sql(
            sqla.text(
                'SELECT name FROM sqlite_master ' +
                f'WHERE type="table" AND name="{table_name}"'
            ),
            engine
        ).shape[0] > 0


    def run_pipeline(self, rerun_steps=[], rerun_all=False):
        for i, step in enumerate(self.steps):
            step.run(rerun=rerun_all or (i in rerun_steps))



class PipelineStep():
    def __init__(self, name, step_func):
        self.name = name
        self.step_func = step_func

    def run(self, rerun=False):
        print(f"Running step: {self.name}")
        # run the step function
        self.step_func(rerun=rerun)