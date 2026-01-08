install.packages(c("mgcv", "randomForest", "BlandAltmanLeh", "ggplot2"))

library(mgcv)
library(randomForest)
library(BlandAltmanLeh)
library(ggplot2)


# ------------------------
# Figure helper functions (TIFF output)
# ------------------------
make_ba_tiff <- function(actual, predicted, filename,
                         main = "Predicted vs Measured Tc (°C)") {
  mean_values <- (actual + predicted) / 2
  differences <- actual - predicted
  bias <- mean(differences)
  loa_low <- bias - 1.96 * sd(differences)
  loa_high <- bias + 1.96 * sd(differences)

  tiff(filename, width = 6.5, height = 5.5, units = "in", res = 300, compression = "lzw")
  par(mar = c(5, 5, 4, 2) + 0.1)
  plot(mean_values, differences,
       main = main,
       xlab = "Mean of Predicted and Measured Tc (°C)",
       ylab = "Actual Tc - Predicted Tc (°C)",
       pch = 1, col = "black")
  abline(h = bias, col = "blue", lwd = 2)
  abline(h = loa_low, col = "red", lty = 2, lwd = 2)
  abline(h = loa_high, col = "red", lty = 2, lwd = 2)
  dev.off()
}

make_pred_tiff <- function(actual, predicted, filename,
                           main = "Test Data: Actual vs Predicted Tc (°C)") {
  tiff(filename, width = 6.5, height = 5.5, units = "in", res = 300, compression = "lzw")
  par(mar = c(5, 5, 4, 2) + 0.1)
  plot(actual, predicted,
       main = main,
       xlab = "Actual Tc (°C)",
       ylab = "Predicted Tc (°C)",
       pch = 16, col = "blue")
  abline(0, 1, col = "red", lwd = 2)
  dev.off()
}

# ------------------------
# Import data
# ------------------------
# EXPECTED FORMAT:
# Column 1 = participant ID
# Column 2 = outcome (Tc) y
# Columns 3–7 = predictors (x1..x5)
data <- read.table("data.txt", header = FALSE) #Change data file name
colnames(data) <- c("id", "y", "x1", "x2", "x3", "x4")

# Basic checks
stopifnot(all(c("id","y","x1","x2","x3","x4") %in% names(data)))

cat("Rows:", nrow(data), "\n")
cat("Participants:", length(unique(data$id)), "\n")

# ------------------------
# Missing data handling
# ------------------------
missing_by_col <- colSums(is.na(data))
cat("Missing values by column:\n")
print(missing_by_col)

# If any missing exist, drop incomplete rows (no imputation)
if (any(missing_by_col > 0)) {
  data <- na.omit(data)
  cat("After dropping missing rows, rows:", nrow(data), "\n")
}

# ------------------------
# Outlier screening (±3 SD on y) - consistent with your prior approach
# ------------------------
z_y <- (data$y - mean(data$y)) / sd(data$y)
outlier_idx <- which(abs(z_y) > 3)

cat("Outliers detected (|z_y| > 3):", length(outlier_idx), "\n")

# If you want to REMOVE outliers, set REMOVE_OUTLIERS <- TRUE
REMOVE_OUTLIERS <- FALSE

if (REMOVE_OUTLIERS && length(outlier_idx) > 0) {
  data <- data[abs(z_y) <= 3, ]
  cat("After outlier removal, rows:", nrow(data), "\n")
}

# ------------------------
# Helper: safe k selection for GAM smooths in each fold
# ------------------------
k_safe <- function(x, k_target = 20, k_min = 5) {
  u <- length(unique(x[!is.na(x)]))
  min(k_target, max(k_min, u - 1))
}

# ------------------------
# LOSO Cross-Validation: store pooled predictions
# ------------------------
pred_store <- data.frame(
  id = integer(),
  y = numeric(),
  pred_gam = numeric(),
  pred_rf = numeric()
)

ids <- unique(data$id)

# RF settings (tweak if slow)
NTREE <- 500
RF_IMPORTANCE <- TRUE  # keep FALSE during LOSO for speed

for (test_id in ids) {
  train_data <- subset(data, id != test_id)
  test_data  <- subset(data, id == test_id)
  
  # ---- GAM ----
  k_x1 <- k_safe(train_data$x1, 20)
  k_x2 <- k_safe(train_data$x2, 20)
  k_x4 <- k_safe(train_data$x3, 20)
  
  gam_model <- gam(
    y ~ s(x1, k = k_x1) +
      s(x2, k = k_x2) +
      x3 +
      s(x4, k = k_x4),
    data = train_data,
    method = "REML",
    select = TRUE
  )
  
  pred_gam <- predict(gam_model, newdata = test_data)
  
  # ---- Random Forest ----
  # Note: for LOSO, we keep mtry default unless you want to tune within each fold.
  # Tuning mtry inside every LOSO fold can be very slow.
  rf_model <- randomForest(
    y ~ x1 + x2 + x3 + x4,
    data = train_data,
    ntree = NTREE,
    importance = RF_IMPORTANCE
  )
  
  pred_rf <- predict(rf_model, newdata = test_data)
  
  # ---- Store pooled predictions ----
  pred_store <- rbind(
    pred_store,
    data.frame(
      id = test_data$id,
      y = test_data$y,
      pred_gam = pred_gam,
      pred_rf = pred_rf
    )
  )
  
  cat("Completed LOSO fold for id =", test_id, "\n")
}

# ------------------------
# Metrics (pooled LOSO predictions)
# ------------------------
calc_metrics <- function(y, yhat, p = 5) {
  n <- length(y)
  err <- y - yhat
  
  sse <- sum(err^2)
  sst <- sum((y - mean(y))^2)
  
  r2 <- 1 - (sse / sst)
  r2_adj <- 1 - ((1 - r2) * (n - 1) / (n - p - 1))
  
  rmse <- sqrt(mean(err^2))
  mae  <- mean(abs(err))
  
  # SEE as you previously computed (n - 2)
  see <- sqrt(sse / (n - 2))
  
  bias <- mean(err)
  loa_low  <- bias - 1.96 * sd(err)
  loa_high <- bias + 1.96 * sd(err)
  
  data.frame(
    n = n,
    Bias = bias,
    LoA_lower = loa_low,
    LoA_upper = loa_high,
    RMSE = rmse,
    MAE = mae,
    SEE = see,
    R2 = r2,
    R2_adj = r2_adj
  )
}

P <- 5  # predictors x1..x5

metrics_gam <- calc_metrics(pred_store$y, pred_store$pred_gam, p = P)
metrics_rf  <- calc_metrics(pred_store$y, pred_store$pred_rf,  p = P)

metrics_gam$model <- "GAM"
metrics_rf$model  <- "RF"

metrics_all <- rbind(metrics_gam, metrics_rf)
metrics_all <- metrics_all[, c("model","n","Bias","LoA_lower","LoA_upper","RMSE","MAE","SEE","R2","R2_adj")]

cat("\n===== POOLED LOSO PERFORMANCE METRICS =====\n")
print(metrics_all)

# ------------------------
# Optional plots (pooled LOSO)
# ------------------------

# Bland–Altman (GAM)
bland.altman.plot(
  pred_store$y, pred_store$pred_gam,
  main = "Bland–Altman (LOSO) - GAM",
  xlab = "Mean of Actual and Predicted Tc",
  ylab = "Actual - Predicted Tc"
)

# Bland–Altman (RF)
bland.altman.plot(
  pred_store$y, pred_store$pred_rf,
  main = "Bland–Altman (LOSO) - Random Forest",
  xlab = "Mean of Actual and Predicted Tc",
  ylab = "Actual - Predicted Tc"
)

# Actual vs Predicted scatter (GAM)
ggplot(pred_store, aes(x = y, y = pred_gam)) +
  geom_point(alpha = 0.4) +
  geom_abline(intercept = 0, slope = 1) +
  labs(title = "Actual vs Predicted Tc (LOSO) - GAM", x = "Actual Tc", y = "Predicted Tc")

# Actual vs Predicted scatter (RF)
ggplot(pred_store, aes(x = y, y = pred_rf)) +
  geom_point(alpha = 0.4) +
  geom_abline(intercept = 0, slope = 1) +
  labs(title = "Actual vs Predicted Tc (LOSO) - Random Forest", x = "Actual Tc", y = "Predicted Tc")

# Save pooled predictions if you want
write.csv(pred_store, "loso_predictions.csv", row.names = FALSE)



# ------------------------
# Paper-style figures (match Figure 2 and Figure 3 formatting)
# ------------------------
# LOSO pooled predictions: create figures for both GAM and RF
make_ba_tiff(pred_store$y, pred_store$pred_gam, "Figure2_BlandAltman_LOSO_GAM.tiff",
             main = "Predicted vs Measured Tc (°C)")
make_pred_tiff(pred_store$y, pred_store$pred_gam, "Figure3_TestDataPrediction_LOSO_GAM.tiff",
               main = "Test Data: Actual vs Predicted Tc (°C)")

make_ba_tiff(pred_store$y, pred_store$pred_rf, "Figure2_BlandAltman_LOSO_RF.tiff",
             main = "Predicted vs Measured Tc (°C)")
make_pred_tiff(pred_store$y, pred_store$pred_rf, "Figure3_TestDataPrediction_LOSO_RF.tiff",
               main = "Test Data: Actual vs Predicted Tc (°C)")

