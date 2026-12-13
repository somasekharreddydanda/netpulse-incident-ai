output "cloud_run_url" {
  value = google_cloud_run_v2_service.netpulse_api.uri
}

output "bigquery_dataset" {
  value = google_bigquery_dataset.telemetry.dataset_id
}
