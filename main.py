from pipelines.step1_data_ingestion import run as step1_data_ingestion
from pipelines.step2_data_clean import run as step2_data_cleaning
from pipelines.step3_feature_engineering import run as step3_feature_engineering
from pipelines.step4_feature_selection import run as step4_feature_selection
from pipelines.step5_model_training import run as step5_model_training
from pipelines.step6_evaluation import run as step6_evaluation
from pipelines.step7_bundle_model import run as step7_bundle_model
from pipelines.step8_dashboard_data import run as step8_dashboard_data

if __name__ == "__main__":
    step1_data_ingestion()
    step2_data_cleaning()
    step3_feature_engineering()
    step4_feature_selection()
    step5_model_training()
    step6_evaluation()
    step7_bundle_model()
    step8_dashboard_data()