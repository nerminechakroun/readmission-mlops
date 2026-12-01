import mlflow

# Utiliser le backend SQLite
mlflow.set_tracking_uri("http://127.0.0.1:5001")

# Créer/utiliser l'expérience
mlflow.set_experiment("readmission_artifacts")

# Démarrer un run
with mlflow.start_run(run_name="Model_Artifact"):

    # Enregistrer le modèle comme artifact
    mlflow.log_artifact("models/readmission_model.joblib")

    print("✅ Artifact enregistré dans MLflow !")
