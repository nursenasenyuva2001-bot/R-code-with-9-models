# ============================================================
# DATA SCIENCE AND MARKETING ANALYTICS
# Yelp Customer Satisfaction Analysis
# Purpose: Load Yelp dataset, run EDA, build 9 ML models,
#          compare model performance, and visualize results
# ============================================================


# ============================================================
# 0. INSTALL AND LOAD REQUIRED PACKAGES
# ============================================================

required_packages <- c(
  "caret",
  "pROC",
  "ggplot2",
  "corrplot",
  "naivebayes",
  "kernlab",
  "nnet",
  "rpart",
  "rpart.plot",
  "ipred",
  "randomForest",
  "gbm"
)

for (pkg in required_packages) {
  if (!require(pkg, character.only = TRUE)) {
    install.packages(pkg, dependencies = TRUE)
    library(pkg, character.only = TRUE)
  }
}


# ============================================================
# 1. LOAD DATA
# ============================================================

if (!file.exists("data_yelp_v2.csv")) {
  stop("Dataset not found. Please place yelp_v2.csv inside the data folder.")
}

data <- read.csv("data_yelp_v2.csv")


# ============================================================
# 2. FIRST DATA CHECK
# ============================================================

head(data)

str(data)

summary(data)


# ============================================================
# 3. CHECK DEPENDENT VARIABLE: CUSTOMER SATISFACTION
# satisfied = 1 if review_stars >= 4
# satisfied = 0 if review_stars < 4
# ============================================================

table(data$satisfied)

prop.table(table(data$satisfied))


# ============================================================
# 4. CLEAN / FIX VARIABLE TYPES
# ============================================================

data$business_price <- as.numeric(data$business_price)

str(data$business_price)


# ============================================================
# 5. CHECK MISSING VALUES
# ============================================================

sum(is.na(data$business_price))

table(data$business_price, useNA = "always")


# ============================================================
# 6. INITIAL BUSINESS INSIGHT: PRICE VS SATISFACTION
# ============================================================

aggregate(
  satisfied ~ business_price,
  data = data,
  mean
)


# ============================================================
# 7. INITIAL BUSINESS INSIGHT: RESTAURANT ATTRIBUTES
# ============================================================

aggregate(
  satisfied ~ has_parking,
  data = data,
  mean
)

aggregate(
  satisfied ~ takes_reservations,
  data = data,
  mean
)

aggregate(
  satisfied ~ outdoor_seating,
  data = data,
  mean
)

aggregate(
  satisfied ~ has_tv,
  data = data,
  mean
)


# ============================================================
# 8. INITIAL BUSINESS INSIGHT: REVIEWER CREDIBILITY
# ============================================================

aggregate(
  satisfied ~ user_is_elite,
  data = data,
  mean
)

aggregate(
  user_review_count ~ satisfied,
  data = data,
  mean
)

aggregate(
  user_fans ~ satisfied,
  data = data,
  mean
)


# ============================================================
# 9. INITIAL BUSINESS INSIGHT: WEEKEND EFFECT
# ============================================================

aggregate(
  satisfied ~ weekend,
  data = data,
  mean
)


# ============================================================
# 10. CREATE CLEAN DATASET FOR MODELING
# ============================================================

model_data <- na.omit(data[, c(
  "satisfied",
  "business_price",
  "business_stars",
  "business_review_count",
  "has_parking",
  "takes_reservations",
  "outdoor_seating",
  "has_tv",
  "user_review_count",
  "user_average_stars",
  "user_fans",
  "user_is_elite",
  "review_length",
  "useful",
  "funny",
  "cool",
  "weekend"
)])

nrow(model_data)

summary(model_data)


# ============================================================
# 11. BASIC LOGISTIC REGRESSION MODEL
# This is useful for initial interpretation
# ============================================================

model_logit_basic <- glm(
  satisfied ~ business_price +
    business_stars +
    business_review_count +
    has_parking +
    takes_reservations +
    outdoor_seating +
    has_tv +
    user_review_count +
    user_average_stars +
    user_fans +
    user_is_elite +
    review_length +
    useful +
    funny +
    cool +
    weekend,
  data = model_data,
  family = binomial
)

summary(model_logit_basic)


# ============================================================
# 12. BASIC LOGISTIC REGRESSION PREDICTIONS
# ============================================================

model_data$predicted_probability <- predict(
  model_logit_basic,
  newdata = model_data,
  type = "response"
)

model_data$predicted_class <- ifelse(
  model_data$predicted_probability >= 0.5,
  1,
  0
)


# ============================================================
# 13. BASIC MODEL PERFORMANCE
# ============================================================

table(
  Actual = model_data$satisfied,
  Predicted = model_data$predicted_class
)

mean(model_data$satisfied == model_data$predicted_class)



# ------------------------------------------------------------
# Parking Availability vs Satisfaction
# ------------------------------------------------------------

parking_sat <- aggregate(
  satisfied ~ has_parking,
  data = data,
  mean
)

parking_sat$satisfied_pct <- parking_sat$satisfied * 100

bp <- barplot(
  parking_sat$satisfied_pct,
  names.arg = c("No Parking", "Parking"),
  main = "Parking Availability vs Satisfaction",
  ylab = "Satisfaction Rate (%)",
  ylim = c(0, 100),
  las = 1
)

text(
  x = bp,
  y = parking_sat$satisfied_pct,
  labels = paste0(round(parking_sat$satisfied_pct, 1), "%"),
  pos = 3
)


# ------------------------------------------------------------
# Reservations vs Satisfaction
# ------------------------------------------------------------

reservation_sat <- aggregate(
  satisfied ~ takes_reservations,
  data = data,
  mean
)

reservation_sat$satisfied_pct <- reservation_sat$satisfied * 100

bp <- barplot(
  reservation_sat$satisfied_pct,
  names.arg = c("No Reservation", "Reservation"),
  main = "Reservations vs Satisfaction",
  ylab = "Satisfaction Rate (%)",
  ylim = c(0, 100),
  las = 1
)

text(
  x = bp,
  y = reservation_sat$satisfied_pct,
  labels = paste0(round(reservation_sat$satisfied_pct, 1), "%"),
  pos = 3
)


# ------------------------------------------------------------
# Outdoor Seating vs Satisfaction
# ------------------------------------------------------------

outdoor_sat <- aggregate(
  satisfied ~ outdoor_seating,
  data = data,
  mean
)

outdoor_sat$satisfied_pct <- outdoor_sat$satisfied * 100

bp <- barplot(
  outdoor_sat$satisfied_pct,
  names.arg = c("No Outdoor Seating", "Outdoor Seating"),
  main = "Outdoor Seating vs Satisfaction",
  ylab = "Satisfaction Rate (%)",
  ylim = c(0, 100),
  las = 1
)

text(
  x = bp,
  y = outdoor_sat$satisfied_pct,
  labels = paste0(round(outdoor_sat$satisfied_pct, 1), "%"),
  pos = 3
)


# ------------------------------------------------------------
# TV Availability vs Satisfaction
# ------------------------------------------------------------

tv_sat <- aggregate(
  satisfied ~ has_tv,
  data = data,
  mean
)

tv_sat$satisfied_pct <- tv_sat$satisfied * 100

bp <- barplot(
  tv_sat$satisfied_pct,
  names.arg = c("No TV", "TV Available"),
  main = "TV Availability vs Satisfaction",
  ylab = "Satisfaction Rate (%)",
  ylim = c(0, 100),
  las = 1
)

text(
  x = bp,
  y = tv_sat$satisfied_pct,
  labels = paste0(round(tv_sat$satisfied_pct, 1), "%"),
  pos = 3
)


# ------------------------------------------------------------
# Weekend vs Satisfaction
# ------------------------------------------------------------

weekend_sat <- aggregate(
  satisfied ~ weekend,
  data = data,
  mean
)

weekend_sat$satisfied_pct <- weekend_sat$satisfied * 100

bp <- barplot(
  weekend_sat$satisfied_pct,
  names.arg = c("Weekday", "Weekend"),
  main = "Weekend vs Satisfaction",
  ylab = "Satisfaction Rate (%)",
  ylim = c(0, 100),
  las = 1
)

text(
  x = bp,
  y = weekend_sat$satisfied_pct,
  labels = paste0(round(weekend_sat$satisfied_pct, 1), "%"),
  pos = 3
)


# ------------------------------------------------------------
# Business Stars vs Satisfaction
# ------------------------------------------------------------

star_sat <- aggregate(
  satisfied ~ business_stars,
  data = data,
  mean
)

star_sat$satisfied_pct <- star_sat$satisfied * 100

plot(
  star_sat$business_stars,
  star_sat$satisfied_pct,
  type = "b",
  xlab = "Business Stars",
  ylab = "Satisfaction Rate (%)",
  main = "Business Stars vs Satisfaction",
  ylim = c(0, 100),
  las = 1
)

text(
  x = star_sat$business_stars,
  y = star_sat$satisfied_pct,
  labels = paste0(round(star_sat$satisfied_pct, 1), "%"),
  pos = 3
)


# ============================================================
# 15. CORRELATION HEATMAP
# ============================================================

cor_data <- model_data[, c(
  "satisfied",
  "business_price",
  "business_stars",
  "business_review_count",
  "has_parking",
  "takes_reservations",
  "outdoor_seating",
  "has_tv",
  "user_review_count",
  "user_average_stars",
  "user_fans",
  "user_is_elite",
  "review_length",
  "useful",
  "funny",
  "cool",
  "weekend"
)]

cor_matrix <- cor(cor_data)

corrplot(
  cor_matrix,
  method = "color",
  type = "upper",
  addCoef.col = "black",
  number.cex = 0.5,
  tl.cex = 0.6,
  tl.col = "black",
  tl.srt = 45,
  title = "Correlation Matrix of Model Variables",
  mar = c(0, 0, 2, 0)
)


# ============================================================
# 16. LOGISTIC REGRESSION COEFFICIENT VISUALIZATION
# ============================================================

coef_data <- summary(model_logit_basic)$coefficients

coef_df <- data.frame(
  Variable = rownames(coef_data),
  Estimate = coef_data[, 1],
  P_Value = coef_data[, 4]
)

coef_df <- coef_df[coef_df$Variable != "(Intercept)", ]

coef_df <- coef_df[order(coef_df$Estimate), ]

par(mar = c(5, 12, 4, 2))

barplot(
  coef_df$Estimate,
  horiz = TRUE,
  names.arg = coef_df$Variable,
  las = 1,
  main = "Logistic Regression Coefficient Estimates",
  xlab = "Coefficient Estimate",
  cex.names = 0.8
)

par(mar = c(5, 4, 4, 2))


# ============================================================
# 17. PREDICTED PROBABILITY DISTRIBUTION
# ============================================================

hist(
  model_data$predicted_probability,
  breaks = 20,
  main = "Predicted Probability of Satisfaction",
  xlab = "Predicted Probability",
  ylab = "Number of Reviews"
)


# ============================================================
# 18. PREPARE DATA FOR MACHINE LEARNING MODELS
# ============================================================

# caret classification models need a factor target variable
# The positive class should be named clearly

model_data$satisfied_factor <- factor(
  ifelse(model_data$satisfied == 1, "Satisfied", "Unsatisfied"),
  levels = c("Unsatisfied", "Satisfied")
)

predictor_vars <- c(
  "business_price",
  "business_stars",
  "business_review_count",
  "has_parking",
  "takes_reservations",
  "outdoor_seating",
  "has_tv",
  "user_review_count",
  "user_average_stars",
  "user_fans",
  "user_is_elite",
  "review_length",
  "useful",
  "funny",
  "cool",
  "weekend"
)

ml_data <- model_data[, c("satisfied_factor", predictor_vars)]

ml_data <- na.omit(ml_data)

# Remove near-zero variance predictors
nzv <- nearZeroVar(ml_data[, predictor_vars])

if (length(nzv) > 0) {
  removed_vars <- predictor_vars[nzv]
  print("Removed near-zero variance variables:")
  print(removed_vars)
  
  ml_data <- ml_data[, -which(names(ml_data) %in% removed_vars)]
}

str(ml_data)

table(ml_data$satisfied_factor)


# ============================================================
# 19. TRAIN-TEST SPLIT
# ============================================================

set.seed(123)

train_index <- createDataPartition(
  ml_data$satisfied_factor,
  p = 0.70,
  list = FALSE
)

train_data <- ml_data[train_index, ]
test_data <- ml_data[-train_index, ]

nrow(train_data)
nrow(test_data)


# ============================================================
# 20. CROSS-VALIDATION SETUP
# ============================================================

ctrl <- trainControl(
  method = "cv",
  number = 5,
  classProbs = TRUE,
  summaryFunction = twoClassSummary,
  savePredictions = "final"
)

model_formula <- satisfied_factor ~ .


# ============================================================
# 21. MODEL 1: LOGISTIC REGRESSION
# ============================================================

set.seed(123)

model_logit <- train(
  model_formula,
  data = train_data,
  method = "glm",
  family = binomial,
  metric = "ROC",
  trControl = ctrl
)

model_logit


# ============================================================
# 22. MODEL 2: NAIVE BAYES
# ============================================================

set.seed(123)

model_nb <- train(
  model_formula,
  data = train_data,
  method = "naive_bayes",
  metric = "ROC",
  trControl = ctrl
)

model_nb


# ============================================================
# 23. MODEL 3: K-NEAREST NEIGHBORS - KNN
# ============================================================

set.seed(123)

model_knn <- train(
  model_formula,
  data = train_data,
  method = "knn",
  metric = "ROC",
  trControl = ctrl,
  preProcess = c("center", "scale"),
  tuneLength = 10
)

model_knn


# ============================================================
# 24. MODEL 4: SUPPORT VECTOR MACHINE - SVM
# ============================================================

set.seed(123)

model_svm <- train(
  model_formula,
  data = train_data,
  method = "svmRadial",
  metric = "ROC",
  trControl = ctrl,
  preProcess = c("center", "scale"),
  tuneLength = 5
)

model_svm


# ============================================================
# 25. MODEL 5: ARTIFICIAL NEURAL NETWORK - ANN
# I
# ============================================================

set.seed(123)

ann_grid <- expand.grid(
  size = c(1, 3, 5),
  decay = c(0.001, 0.01, 0.1)
)

model_ann <- train(
  model_formula,
  data = train_data,
  method = "nnet",
  metric = "ROC",
  trControl = ctrl,
  preProcess = c("center", "scale"),
  tuneGrid = ann_grid,
  trace = FALSE,
  maxit = 500,
  MaxNWts = 10000
)

model_ann


# ============================================================
# 26. MODEL 6: DECISION TREE
# ============================================================

set.seed(123)

model_tree <- train(
  model_formula,
  data = train_data,
  method = "rpart",
  metric = "ROC",
  trControl = ctrl,
  tuneLength = 10
)

model_tree

rpart.plot(
  model_tree$finalModel,
  main = "Decision Tree for Customer Satisfaction"
)


# ============================================================
# 27. MODEL 7: BAGGING
# Bootstrap Aggregating
# ============================================================

set.seed(123)

model_bagging <- train(
  model_formula,
  data = train_data,
  method = "treebag",
  metric = "ROC",
  trControl = ctrl
)

model_bagging


# ============================================================
# 28. MODEL 8: RANDOM FOREST
# Safer version
# ============================================================

set.seed(123)

library(randomForest)

model_rf <- train(
  model_formula,
  data = train_data,
  method = "rf",
  metric = "ROC",
  trControl = ctrl,
  tuneGrid = expand.grid(
    mtry = c(2, 4, 6, 8)
  ),
  ntree = 100,
  importance = TRUE
)

model_rf


# ============================================================
# 29. MODEL 9: GRADIENT BOOSTING
# Safer version
# ============================================================

set.seed(123)

library(gbm)

gbm_grid <- expand.grid(
  n.trees = c(50, 100),
  interaction.depth = c(1, 3),
  shrinkage = c(0.01, 0.1),
  n.minobsinnode = c(10)
)

model_gbm <- train(
  model_formula,
  data = train_data,
  method = "gbm",
  metric = "ROC",
  trControl = ctrl,
  tuneGrid = gbm_grid,
  verbose = FALSE
)

model_gbm


# ============================================================
# 30. STORE ALL MODELS
# ============================================================

models <- list(
  "Logistic Regression" = model_logit,
  "Naive Bayes" = model_nb,
  "KNN" = model_knn,
  "SVM" = model_svm,
  "ANN" = model_ann,
  "Decision Tree" = model_tree,
  "Bagging" = model_bagging,
  "Random Forest" = model_rf,
  "Gradient Boosting" = model_gbm
)


# ============================================================
# 31. MODEL PREDICTIONS AND PERFORMANCE COMPARISON
# ============================================================

results <- data.frame(
  Model = character(),
  Accuracy = numeric(),
  Sensitivity = numeric(),
  Specificity = numeric(),
  Precision = numeric(),
  F1 = numeric(),
  AUC = numeric(),
  stringsAsFactors = FALSE
)

confusion_matrices <- list()
roc_objects <- list()

for (model_name in names(models)) {
  
  current_model <- models[[model_name]]
  
  pred_class <- predict(
    current_model,
    newdata = test_data
  )
  
  pred_prob <- predict(
    current_model,
    newdata = test_data,
    type = "prob"
  )[, "Satisfied"]
  
  cm <- confusionMatrix(
    pred_class,
    test_data$satisfied_factor,
    positive = "Satisfied"
  )
  
  confusion_matrices[[model_name]] <- cm
  
  roc_obj <- roc(
    response = test_data$satisfied_factor,
    predictor = pred_prob,
    levels = c("Unsatisfied", "Satisfied")
  )
  
  roc_objects[[model_name]] <- roc_obj
  
  auc_value <- as.numeric(auc(roc_obj))
  
  results <- rbind(
    results,
    data.frame(
      Model = model_name,
      Accuracy = as.numeric(cm$overall["Accuracy"]),
      Sensitivity = as.numeric(cm$byClass["Sensitivity"]),
      Specificity = as.numeric(cm$byClass["Specificity"]),
      Precision = as.numeric(cm$byClass["Precision"]),
      F1 = as.numeric(cm$byClass["F1"]),
      AUC = auc_value
    )
  )
}

results <- results[order(results$Accuracy, decreasing = TRUE), ]

results


# ============================================================
# 32. PRINT CONFUSION MATRICES
# ============================================================

for (model_name in names(confusion_matrices)) {
  cat("\n====================================================\n")
  cat("Confusion Matrix:", model_name, "\n")
  cat("====================================================\n")
  print(confusion_matrices[[model_name]])
}


# ============================================================
# 33. VISUALIZE MODEL ACCURACY COMPARISON
# ============================================================

ggplot(results, aes(x = reorder(Model, Accuracy), y = Accuracy)) +
  geom_bar(stat = "identity", fill = "steelblue") +
  coord_flip() +
  geom_text(
    aes(label = paste0(round(Accuracy * 100, 1), "%")),
    hjust = -0.1,
    size = 4
  ) +
  ylim(0, 1) +
  labs(
    title = "Comparison of Machine Learning Models by Accuracy",
    x = "Model",
    y = "Accuracy"
  ) +
  theme_minimal()


# ============================================================
# 34. VISUALIZE AUC COMPARISON
# ============================================================

ggplot(results, aes(x = reorder(Model, AUC), y = AUC)) +
  geom_bar(stat = "identity", fill = "darkgreen") +
  coord_flip() +
  geom_text(
    aes(label = round(AUC, 3)),
    hjust = -0.1,
    size = 4
  ) +
  ylim(0, 1) +
  labs(
    title = "Comparison of Machine Learning Models by AUC",
    x = "Model",
    y = "AUC"
  ) +
  theme_minimal()


# ============================================================
# 35. FULL METRIC COMPARISON VISUALIZATION
# ============================================================

results_long <- reshape(
  results,
  varying = c(
    "Accuracy",
    "Sensitivity",
    "Specificity",
    "Precision",
    "F1",
    "AUC"
  ),
  v.names = "Value",
  timevar = "Metric",
  times = c(
    "Accuracy",
    "Sensitivity",
    "Specificity",
    "Precision",
    "F1",
    "AUC"
  ),
  direction = "long"
)

ggplot(results_long, aes(x = reorder(Model, Value), y = Value)) +
  geom_bar(stat = "identity", fill = "steelblue") +
  coord_flip() +
  facet_wrap(~ Metric) +
  labs(
    title = "Performance Metrics by Model",
    x = "Model",
    y = "Metric Value"
  ) +
  theme_minimal()


# ============================================================
# 36. ROC CURVES FOR ALL MODELS
# ============================================================

roc_data <- data.frame()

for (model_name in names(models)) {
  
  roc_obj <- roc_objects[[model_name]]
  
  temp_roc <- data.frame(
    FPR = 1 - roc_obj$specificities,
    TPR = roc_obj$sensitivities,
    Model = model_name
  )
  
  roc_data <- rbind(roc_data, temp_roc)
}

ggplot(roc_data, aes(x = FPR, y = TPR, group = Model, linetype = Model)) +
  geom_line(linewidth = 1) +
  geom_abline(
    intercept = 0,
    slope = 1,
    linetype = "dashed"
  ) +
  labs(
    title = "ROC Curves for Machine Learning Models",
    x = "False Positive Rate",
    y = "True Positive Rate"
  ) +
  theme_minimal()


# ============================================================
# 37. VARIABLE IMPORTANCE PLOTS
# ============================================================

rf_importance <- varImp(model_rf)

plot(
  rf_importance,
  main = "Random Forest Variable Importance"
)

gbm_importance <- varImp(model_gbm)

plot(
  gbm_importance,
  main = "Gradient Boosting Variable Importance"
)

logit_importance <- varImp(model_logit)

plot(
  logit_importance,
  main = "Logistic Regression Variable Importance"
)


# ============================================================
# 38. SUMMARY STATISTICS TABLE
# ============================================================

summary_table <- data.frame(
  Variable = names(model_data[, predictor_vars]),
  Mean = sapply(model_data[, predictor_vars], mean),
  SD = sapply(model_data[, predictor_vars], sd),
  Min = sapply(model_data[, predictor_vars], min),
  Max = sapply(model_data[, predictor_vars], max)
)

summary_table


# ============================================================
# 39. SAVE RESULTS
# ============================================================

write.csv(
  results,
  "model_comparison_9_models.csv",
  row.names = FALSE
)

write.csv(
  summary_table,
  "summary_statistics.csv",
  row.names = FALSE
)

sink("confusion_matrices_9_models.txt")

for (model_name in names(confusion_matrices)) {
  cat("\n====================================================\n")
  cat("Confusion Matrix:", model_name, "\n")
  cat("====================================================\n")
  print(confusion_matrices[[model_name]])
}

sink()


# ============================================================
# 40. IDENTIFY BEST MODEL
# ============================================================

best_model_accuracy <- results[which.max(results$Accuracy), ]

best_model_auc <- results[which.max(results$AUC), ]

cat("\nBest Model by Accuracy:\n")
print(best_model_accuracy)

cat("\nBest Model by AUC:\n")
print(best_model_auc)


# ============================================================
# 41. FINAL BUSINESS INTERPRETATION HELPER
# ============================================================

cat("\n====================================================\n")
cat("FINAL MODEL COMPARISON SUMMARY\n")
cat("====================================================\n")

cat("\nThe best model according to Accuracy is:\n")
cat(best_model_accuracy$Model, 
    "with Accuracy =", 
    round(best_model_accuracy$Accuracy * 100, 2), "%\n")

cat("\nThe best model according to AUC is:\n")
cat(best_model_auc$Model, 
    "with AUC =", 
    round(best_model_auc$AUC, 3), "\n")

cat("\nNote:\n")
cat("Accuracy shows the percentage of correct predictions.\n")
cat("AUC is useful because it evaluates how well the model separates satisfied and unsatisfied customers.\n")
cat("If the dataset is imbalanced, AUC and F1-score are often better performance indicators than Accuracy alone.\n")
