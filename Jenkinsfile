// One reusable pipeline: pick which model to train with the MODEL parameter.
pipeline {
  agent any
  parameters {
    choice(name: 'MODEL', choices: ['price_predictor', 'build_failure'], description: 'Model to train')
  }
  environment {
    MLFLOW_TRACKING_URI = 'http://mlflow:5000'
    ARTIFACTS_DIR       = '/artifacts'
  }
  stages {
    stage('Setup') {
      steps {
        sh 'python3 -m venv .venv && .venv/bin/pip install -q -r models/requirements.txt'
      }
    }
        stage('Train + gate') {
      steps {
        script {
          // exit 0 = promoted, 2 = rejected by gate (build goes UNSTABLE, not FAILED)
          def dataArg = params.MODEL == 'price_predictor' ? '--data /var/jenkins_home/cars.csv' : ''
          def rc = sh(returnStatus: true, script: ".venv/bin/python models/${params.MODEL}/train.py ${dataArg}")
          if (rc == 2) { unstable('Challenger did not beat the champion - not deployed') }
          else if (rc != 0) { error("Training failed (exit ${rc})") }
        }
      }
    }
    stage('Reload API') {
      when { expression { currentBuild.currentResult == 'SUCCESS' } }
      steps { sh "curl -sf -X POST http://api:8000/admin/reload/${params.MODEL}" }
    }
  }
  post {
    always { echo "Result: ${currentBuild.currentResult}" }
    // TODO phase 3: POST build result to the collector API for the Grafana dashboard
  }
}
