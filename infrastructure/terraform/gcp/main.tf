terraform {
  required_version = ">= 1.6.0"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 5.35"
    }
  }
}

provider "google" {
  project = var.gcp_project
  region  = var.gcp_region
}

resource "google_service_account" "netpulse_runner" {
  account_id   = "netpulse-runner"
  display_name = "NetPulse Cloud Run & Pipeline Least-Privilege SA"
}

resource "google_bigquery_dataset" "telemetry" {
  dataset_id = "netpulse_telemetry"
  location   = var.gcp_region
}

resource "google_project_iam_member" "bq_data_editor" {
  project = var.gcp_project
  role    = "roles/bigquery.dataEditor"
  member  = "serviceAccount:${google_service_account.netpulse_runner.email}"
}

resource "google_cloud_run_v2_service" "netpulse_api" {
  name     = "netpulse-incident-api"
  location = var.gcp_region
  template {
    service_account = google_service_account.netpulse_runner.email
    containers {
      image = "gcr.io/${var.gcp_project}/netpulse-incident-ai:latest"
      ports {
        container_port = 8001
      }
    }
  }
}
