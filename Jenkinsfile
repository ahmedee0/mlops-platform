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
        stage('Test') {
      steps { sh '.venv/bin/pip install -q -r requirements-test.txt && .venv/bin/python -m pytest -q tests' }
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
    always {
      echo "Result: ${currentBuild.currentResult}"
      sh """curl -sf -X POST http://api:8000/builds -H 'Content-Type: application/json' -d '{"model":"${params.MODEL}","build_number":${env.BUILD_NUMBER},"result":"${currentBuild.currentResult}","duration_ms":${currentBuild.duration}}' || echo 'Could not save build result'"""
    }
  }
}
