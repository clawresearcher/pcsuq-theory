library(ggplot2)
library(extrafont)
#font_import(prompt = FALSE)         # Only once — takes a while
#loadfonts(device = "win")           # Use "pdf" or "postscript" on macOS/Linux


#PCS-CQR old definition function
library(quantreg)
library(quantregForest)
library(randomForest)
library(mgcv)
library(FNN)
library(np)
library(locfit)
library(gbm)
library(qgam)
library(xgboost)
library(ggplot2)
library(gridExtra)
library(matrixStats)
library(plotly)
library(rgl)
library(akima)

PCS_CQR = function(X, Y, new_points, 
                   minimum_lambda = 1, maximum_lambda = 10,  
                   number_of_bootstraps = 30, desired_coverage = 0.9, 
                   train_calib_split = 0.5, symmetric_noise = TRUE){
  
  #data handling and splitting
  data_original = data.frame(X=X, Y=Y)
  X=data.frame(X); Y=data.frame(Y); 
  
  d = ncol(X); if (is.null(nrow(X))) {d=1} 
  names(data_original) <- c(paste0("X", 1:d), "Y")
  new_points = data.frame(new_points); names(new_points) <- c(paste0("X", 1:d))
  my_sequence = rbind(X, new_points)
  
  n=nrow(Y);
  train = 1:(n*train_calib_split); calib = (n*train_calib_split+1):n
  
  X_train = X[train,]; Y_train = Y[train,];
  X_calib = X[calib,]; Y_calib = Y[calib,];
  
  n_train = length(Y_train); n_calib = length(Y_calib); 
  index_sequences = (n_train+1):(n_train+n_calib)
  
  create_formula = function(X, smoothing=TRUE){
    form="Y ~ "
    d= ncol(X); if (is.null(nrow(X))) {d=1} 
    if(d==1){if(smoothing==FALSE)return(as.formula('Y~X1'))else return(as.formula('Y~s(X1)'))}
    if(smoothing==TRUE){
      for (i in 1:d) {#Discrete variable is if it contains <=9 different values
        if (  length(unique(X[,i]))>9  ) {form=paste(form, paste0("s(X", i,  ")+"))}
        if (  length(unique(X[,i]))<=9) {form=paste(form, paste0("as.factor(X", i,  ")+"))  }
      }
    }
    if(smoothing==FALSE){
      for (i in 1:d) {form=paste(form, paste0("X", i, "+"))}
    }
    
    form=substr(form,1,nchar(form)-1)
    return(as.formula(form))
  }
  
  #######################################
  #######################################
  ###########Alleatoric estimate stable##
  #######################################
  #######################################
  X = X_train; Y = Y_train
  n=length(Y_train);
  data = data.frame(X=X_train, Y=Y_train);   names(data) <- c(paste0("X", 1:d), "Y")
  
  quantile_estimates_0.95 = c()
  quantile_estimates_0.5 = c()
  quantile_estimates_0.05 = c()
  
  sink(tempfile()) #This should stop from printing to the console (verboise=FALSE doesnt work)
  for(i in 1:number_of_bootstraps){
    
    data_bootstrapped <- data[sample(1:n, n, replace = TRUE),]
    names(data_bootstrapped) <- c(paste0("X", 1:d), "Y")
    if(d==1){newdata = data.frame(X1 = c(my_sequence))}else{newdata = my_sequence}
    
    #Fit 95% quantile and predict it on new_data
    fit_f <- qgam(create_formula(X), data = data_bootstrapped, qu = (1+desired_coverage)/2)
    quantile_estimates_0.95 = cbind(quantile_estimates_0.95,predict(fit_f, newdata = newdata))  
    
    
    fit_f <- qgam(create_formula(X), data = data_bootstrapped, qu = 0.5)
    quantile_estimates_0.5 = cbind(quantile_estimates_0.5,predict(fit_f, newdata = newdata))  
    
    
    fit_f <- qgam(create_formula(X), data = data_bootstrapped, qu = (1-desired_coverage)/2)
    quantile_estimates_0.05 = cbind(quantile_estimates_0.05,predict(fit_f, newdata = newdata))  
    
    
  }
  sink()
  
  for(i in 1:nrow(quantile_estimates_0.95)){
    for(j in 1:ncol(quantile_estimates_0.95)){ 
      quantile_estimates_0.95[i,j]= max(quantile_estimates_0.95[i,j], quantile_estimates_0.5[i,j])
      quantile_estimates_0.05[i,j]= min(quantile_estimates_0.5[i,j], quantile_estimates_0.05[i,j])
    }}
  
  
  prediction_quant0.95 = apply(quantile_estimates_0.95,1, median)
  prediction_quant0.5 = apply(quantile_estimates_0.5, 1, median)
  prediction_quant0.05 = apply(quantile_estimates_0.05,1, median)
  
  
  #######################################
  #######################################
  ############Epistemic estimate stable##
  #######################################
  #######################################
  PCS_estimates_gam = c()
  PCS_estimates_locfit = c()
  PCS_estimates_median = c()
  
  for(i in 1:number_of_bootstraps){
    data_bootstrapped <- data[sample(1:n, n, replace = TRUE),]
    names(data_bootstrapped) <- c(paste0("X", 1:d), "Y")
    fit_f =gam(create_formula(X),sp=0.00, data = data_bootstrapped)
    if(d==1){PCS_estimates_gam = cbind(PCS_estimates_gam, 
                                       predict(fit_f, newdata = data.frame(X1 = c(my_sequence))) )
    }else{PCS_estimates_gam = cbind(PCS_estimates_gam, predict(fit_f, newdata = my_sequence))}
    
    if(d<3){ #locfit is not implemented for d>2 :( :( :( 
      data_bootstrapped <- data[sample(1:n, n, replace = TRUE),]
      names(data_bootstrapped) <- c(paste0("X", 1:d), "Y")
      fit_f <- locfit(create_formula(X, FALSE), data = data_bootstrapped)
      if(d==1){PCS_estimates_locfit = cbind(PCS_estimates_locfit, 
                                            predict(fit_f, newdata = data.frame(X1 = c(my_sequence))))
      }else{PCS_estimates_locfit = cbind(PCS_estimates_locfit, 
                                         predict(fit_f, newdata = my_sequence))}
    }
  }
  
  if(symmetric_noise==TRUE){
    PCS_lower = apply(cbind(PCS_estimates_gam,PCS_estimates_locfit,prediction_quant0.5), 1, quantile, 0.05)
    PCS_upper = apply(cbind(PCS_estimates_gam,PCS_estimates_locfit,prediction_quant0.5), 1, quantile, 0.95)
    prediction_f_PCS = apply(cbind(PCS_estimates_gam,PCS_estimates_locfit,prediction_quant0.5), 1, median)
  }else{
    PCS_lower = apply(cbind(PCS_estimates_gam,PCS_estimates_locfit), 1, quantile, 0.05)
    PCS_upper = apply(cbind(PCS_estimates_gam,PCS_estimates_locfit), 1, quantile, 0.95)
    prediction_f_PCS = apply(cbind(PCS_estimates_gam,PCS_estimates_locfit), 1, median)
  }
  
  
  
  #######################################
  #######################################
  #############Calibration###############
  #######################################
  #######################################
  X = X_calib; Y = Y_calib
  n=length(Y);
  
  #estimate gamma given a fixed lambda
  estimate_gamma = function(lambda, f=prediction_f_PCS){
    l =  (prediction_quant0.5 - prediction_quant0.05) + lambda*(prediction_f_PCS -  PCS_lower)   
    u =  (prediction_quant0.95- prediction_quant0.5) + lambda*(PCS_upper - prediction_f_PCS)   
    
    score = c()
    for(i in 1:n){
      index =  index_sequences[i]
      s = max(    (f[index] - Y[i])/(l[index]),   
                  (Y[i] - f[index])/(u[index]) )
      score = c(score, s)
    }
    gamma = quantile(score, desired_coverage)
    return(gamma)
  }
  
  final_sizes_of_prediction_set = c()
  for(lambda in seq(minimum_lambda, 10, by=0.1)){
    
    gamma = estimate_gamma(lambda)
    
    lower_int = prediction_f_PCS - gamma*( (prediction_quant0.5 - prediction_quant0.05) + lambda*(prediction_f_PCS -  PCS_lower)   )
    upper_int = prediction_f_PCS + gamma*( (prediction_quant0.95- prediction_quant0.5) + lambda*(PCS_upper - prediction_f_PCS)   )
    
    positive_part = function(x){if(x>0){return(x)}else{return(0)}}
    size_of_interval = 0
    for(i in 1:n){
      index =  index_sequences[i]
      # loss = upper_int[index] - lower_int[index]
      loss = 0.05*positive_part(upper_int[index] - Y[i]) +
        0.95*positive_part(Y[i] - upper_int[index]) +
        0.95*positive_part(lower_int[index] - Y[i]) +
        0.05*positive_part(Y[i] - lower_int[index]) 
      size_of_interval = size_of_interval + loss
    }
    
    
    size_of_interval = size_of_interval/n
    final_sizes_of_prediction_set = c(final_sizes_of_prediction_set, size_of_interval)
  }
  
  lambda = seq(minimum_lambda, maximum_lambda, by=0.1)[which.min(final_sizes_of_prediction_set)]
  gamma = estimate_gamma(lambda)
  
  
  PCS_CQR_lower = prediction_f_PCS - gamma*( (prediction_quant0.5 - prediction_quant0.05) + lambda*(prediction_f_PCS -  PCS_lower)   )
  PCS_CQR_upper = prediction_f_PCS + gamma*( (prediction_quant0.95- prediction_quant0.5) + lambda*(PCS_upper - prediction_f_PCS)   )
  
  
  #CQR
  gamma_CQR = estimate_gamma(0, f=prediction_quant0.5)
  CQR_lower = prediction_quant0.5 - gamma_CQR*(prediction_quant0.5 - prediction_quant0.05)
  CQR_upper = prediction_quant0.5 + gamma_CQR*(prediction_quant0.95- prediction_quant0.5)  
  
  #PCS
  gamma_PCS = estimate_gamma(10000, f=prediction_f_PCS)*10000
  PCS_lower = prediction_f_PCS - gamma_PCS*(prediction_f_PCS - PCS_lower)
  PCS_upper = prediction_f_PCS + gamma_PCS*(PCS_upper - prediction_f_PCS)
  
  
  #Naive CQR
  #estimate gamma given a fixed lambda
  estimate_gamma_for_naive_intervals = function(f=prediction_f_PCS){
    score = c()
    for(i in 1:n){
      index = index_sequences[i]
      s = abs(f[index] - Y[i])
      score = c(score, s)
    }
    gamma = quantile(score, desired_coverage)
    return(gamma)
  }
  gamma_naive = estimate_gamma_for_naive_intervals(f=prediction_f_PCS)
  lower_naive = prediction_f_PCS - gamma_naive
  upper_naive = prediction_f_PCS + gamma_naive
  
  
  n=length(data_original$Y)
  if(!is.null(new_points)){
    m=length(new_points$X1)
    prediction_f_PCS = prediction_f_PCS[(n+1):(n+m)]
    PCS_CQR_lower = PCS_CQR_lower[(n+1):(n+m)]
    PCS_CQR_upper = PCS_CQR_upper[(n+1):(n+m)]
    PCS_lower = PCS_lower[(n+1):(n+m)]
    PCS_upper = PCS_upper[(n+1):(n+m)]
    CQR_lower = CQR_lower[(n+1):(n+m)]
    CQR_upper = CQR_upper[(n+1):(n+m)]
    lower_naive = lower_naive[(n+1):(n+m)]
    upper_naive = upper_naive[(n+1):(n+m)]
    my_sequence = my_sequence[(n+1):(n+m),]
  }
  sink()#Printing to console is back
  return(list(mean_estimate = prediction_f_PCS,
              PCS_CQR_lower = PCS_CQR_lower, PCS_CQR_upper = PCS_CQR_upper,
              PCS_lower = PCS_lower, PCS_upper = PCS_upper,
              CQR_lower = CQR_lower, CQR_upper = CQR_upper, 
              lower_naive = lower_naive, upper_naive = upper_naive,
              my_sequence = my_sequence, lambda = lambda))
}



theme_set(
  theme_minimal(base_family = "DejaVu Serif", base_size = 14) +
    theme(
      axis.title = element_text(size = 16),
      plot.title = element_text(size = 17, face = "bold"),
      legend.text = element_text(size = 14),
      axis.text = element_text(size = 14),
      legend.background = element_blank()
    )
)


color_CLEAR <- "#6B8E23"  # Sage green
color_CQR   <- "#4682B4"  # Steel blue
color_PCS   <- "#D2691E"  # Burnt orange
color_f = 'purple'

alpha_clear <- 0.3
alpha_cqr   <- 0.6
alpha_pcs   <- 0.5

# Data generation
set.seed(123)
n <- 1000
X <- rt(n, df = 10)
sigma_sq <- 20 / (1 + 10 * X^2)
epsilon <- rnorm(n, mean = 0, sd = sqrt(sigma_sq))
Y <- 2 + 3 * X + 0.2 * X^2 + epsilon
data <- data.frame(X, Y)

# Fit model
model <- lm(Y ~ X + I(X^2), data = data)
model$coefficients[3] <- 0.15

# Predictions
my_seq <- seq(min(X) - 1, max(X) + 1, length.out = 500)
predictions <- predict(model, newdata = data.frame(X = my_seq), se.fit = TRUE)
se_fit <- predictions$se.fit
t_value <- qt(0.9999999999999999, df = n - 3)

# Confidence and prediction intervals
lower_mean <- predictions$fit - t_value * se_fit
upper_mean <- predictions$fit + t_value * se_fit
std_dev <- sqrt(20 / (1 + 10 * my_seq^2))
lower_pred <- predictions$fit - 1.645 * std_dev
upper_pred <- predictions$fit + 1.645 * std_dev

# Combine into one data frame
plot_df <- data.frame(
  X = my_seq,
  fit = predictions$fit,
  lower_mean = lower_mean,
  upper_mean = upper_mean,
  lower_pred = lower_pred,
  upper_pred = upper_pred
)
data <- data.frame(X, Y)


p1 <- ggplot() +
  geom_point(data = data, aes(x = X, y = Y), color = "black", alpha = 0.5, size = 1) +
  geom_ribbon(data = plot_df, aes(x = X, ymin = lower_pred, ymax = upper_pred, fill = "Aleatoric uncertainty"), alpha = alpha_cqr) +
  geom_ribbon(data = plot_df, aes(x = X, ymin = lower_mean, ymax = upper_mean, fill = "Epistemic uncertainty"), alpha = alpha_pcs) +
  geom_line(data = plot_df, aes(x = X, y = fit), color = color_f, linewidth = 0.7) +
  scale_fill_manual(name = "", values = c("Epistemic uncertainty" = color_PCS, "Aleatoric uncertainty" = color_CQR)) +
  coord_cartesian(ylim = c(-15, 20)) +
  labs(title = "", x = "X", y = "Y") +
  theme_minimal(base_size = 14) +
  theme(
    plot.title = element_text(face = "bold", hjust = 0.5),
    legend.position = c(0.54, 1.03),
    legend.justification = c("right", "top"),
    legend.background = element_blank(),  # No background
    legend.title = element_text(size = 11),
    legend.text = element_text(size = 12)
  )













library(ggplot2)
library(ggpattern)
library(patchwork)


#Picture 3 - Real estimates
set.seed(123)
#Creating data
mu <- function(x) { 
  return(5 + 3 * x + abs(x)^(1.75))
}
sigma_sq <- function(X){ 1 + 3 / (1 + abs(X)^(2))}  

n <-  1000; 
X <- rt(n, df=15)
Y=c(); 
for (i in 1:n) Y[i] <- mu(X[i])+sigma_sq(X[i])*rnorm(1)
data <- data.frame(X, Y)



new_points = seq(-7, 6, by = 0.25) #This is the sequence of where we compute the resulting plots
#estimate= PCS_CQR(X = data.frame(X1 = X), Y, 
#                  new_points = new_points, minimum_lambda=7, 
#                  number_of_bootstraps = 100)



# Plotting dataframe
plot_df <- data.frame(
  X = new_points,
  mean = estimate$mean_estimate,
  CQR_lower = estimate$CQR_lower,
  CQR_upper = estimate$CQR_upper,
  PCS_CQR_lower = estimate$PCS_CQR_lower,
  PCS_CQR_upper = estimate$PCS_CQR_upper, 
  PCS_lower = estimate$PCS_lower/2,
  PCS_upper = estimate$PCS_upper/2
)

# Compute original half-width of PCS interval
PCS_halfwidth <- (estimate$PCS_upper - estimate$PCS_lower) / 2 * 0.9  # less than the original width

# Center around the estimated mean (hat(f))
PCS_lower_half <- estimate$mean_estimate - PCS_halfwidth
PCS_upper_half <- estimate$mean_estimate + PCS_halfwidth

# Updated plotting dataframe
plot_df <- data.frame(
  X = new_points,
  mean = estimate$mean_estimate,
  CQR_lower = estimate$CQR_lower,
  CQR_upper = estimate$CQR_upper,
  PCS_CQR_lower = estimate$PCS_CQR_lower,
  PCS_CQR_upper = estimate$PCS_CQR_upper, 
  PCS_lower = PCS_lower_half,
  PCS_upper = PCS_upper_half
)

data_df <- data.frame(
  X = as.numeric(unlist(X)),
  Y = as.numeric(unlist(Y))
)







p2 <- ggplot() +
  geom_point(data = data_df, aes(x = X, y = Y), color = "black", alpha = 0.5, size = 1) +
  geom_ribbon(data = plot_df, aes(x = X, ymin = PCS_lower, ymax = PCS_upper, fill = "Ensembles (PCS)"), alpha = alpha_pcs, color = color_PCS, size = 0.75) +
  geom_ribbon(data = plot_df, aes(x = X, ymin = PCS_CQR_lower, ymax = PCS_CQR_upper, fill = "CLEAR"), alpha = alpha_clear, color = color_CLEAR, size = 0.75) +
  geom_ribbon(data = plot_df, aes(x = X, ymin = CQR_lower, ymax = CQR_upper, fill = "CQR"), alpha =alpha_cqr, color = color_CQR, size = 0.75) +
  geom_line(data = plot_df, aes(x = X, y = mean), color = color_f, linewidth = 0.9) +
  scale_fill_manual(name = "", values = c("Ensembles (PCS)" = color_PCS, "CQR" = color_CQR, "CLEAR" = color_CLEAR)) +
  coord_cartesian(ylim = c(min(data_df$Y - 1), max(data_df$Y + 5)), xlim = c(-5, 5)) +
  labs(x = "X", y = "Y") +
  theme_minimal(base_size = 14) +
  theme(
    legend.position = c(0.05, 0.95),
    legend.justification = c("left", "top"),
    legend.background = element_blank(),  # No background
    legend.title = element_blank(),
    legend.text = element_text(size = 12)
  )

p1 + p2 + plot_layout(ncol = 2)




w=10
h=4
ggsave("first_plot.pdf", p1 + p2 + plot_layout(ncol = 2),
       device = cairo_pdf,    # For proper font embedding
       width = w, height = h,  # Adjust to match your on-screen aspect
       units = "in", dpi = 300)
