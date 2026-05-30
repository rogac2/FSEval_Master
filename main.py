from sdufseval import FSEVAL
import numpy as np
from fs_func import laplacian_score_feature_importance, correlation_feature_importance, variance_feature_importance, vcsdfs, random_fs, mcfs, scfs
from dim_eval import sammon_stress_eval, kruskal_stress_eval, trustworthiness_eval, continuity_eval, spearman_eval, lcmc_eval

if __name__ == "__main__":

    DATASETS_TO_RUN = [
    'lung_discrete', 'colon', 'Yale', 'GLIOMA', 'warpAR10P', 'ORL', 
    'warpPIE10P', 'leukemia', 'ALLAML', 'Prostate_GE', 'lung', 'Isolet', 
    'TOX_171', 'pixraw10P', 'orlraws10P', 'CLL_SUB_111', 'madelon', 
    'COIL20', 'Carcinom', 'GLI_85', 'arcene', 'SMK_CAN_187', 'gisette'
    ]

    evaluator = FSEVAL(
        output_dir="benchmark_results", 
        avg_steps=5,
        eval_type=["custom"],
        custom_metrics = {
            "Sammon_stress": sammon_stress_eval,
            "Kruskal_stress": kruskall_stress_eval,
            "Trustworthiness": trustworthiness_eval,
            "Continuity": continuity_eval,
            "Spearman": spearman_eval,
            "LCMC": lcmc_eval
        }
    )

    methods_list = [
        {
            'name': 'Laplacian_Score',
            'type': 'supervised', 
            'stochastic': False, 
            'func': laplacian_score_feature_importance
        },
        {
            'name': 'Variance Feature Importance',
            'type': 'supervised', 
            'stochastic': False, 
            'func': variance_feature_importance
        },
        {
            'name': 'Correlation Feature Importance',
            'type': 'supervised', 
            'stochastic': False, 
            'func': correlation_feature_importance
        },
        {
            'name': 'VCSDFS',
            'type': 'supervised', 
            'stochastic': False, 
            'func': vcsdfs
        },
        {
            'name': 'Random',
            'type': 'supervised', 
            'stochastic': True, 
            'func': random_fs  
        },
        {
            'name': 'MCFS',
            'type': 'supervised', 
            'stochastic': False, 
            'func': mcfs   
        },
        {
            'name': 'SCFS',
            'type': 'supervised', 
            'stochastic': False, 
            'func': scfs   
        }
    ]

    print(">>> Starting Integrated Evaluation (Global & Local metrics)...")
    evaluator.run(DATASETS_TO_RUN, methods_list)

    print("\n>>> Starting Scalability Analysis...")
    evaluator.timer(
        methods=methods_list, 
        vary_param='both', 
        time_limit=36000 
    )