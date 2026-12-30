# Mixed-effects logistic regressions of the rating study from the published ratings file (lme4::glmer, Laplace approximation).
# Intercept only, random intercepts for participant and item, 95% profile-likelihood interval, two-sided likelihood-ratio test.
# Run: Rscript --vanilla code/rating_glmer.R ratings/ratings.csv OUT.csv
suppressPackageStartupMessages(library(lme4))
a <- commandArgs(TRUE); d <- read.csv(a[1], stringsAsFactors = FALSE)
d <- d[d$excluded == 0 & d$choice != "none", ]; d$y <- as.integer(d$choice == "model")
ctl <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
fit <- function(x, name) {
  m  <- suppressMessages(glmer(y ~ 1 + (1 | participant_id) + (1 | item_code), x, binomial, control = ctl))
  m0 <- suppressMessages(glmer(y ~ 0 + (1 | participant_id) + (1 | item_code), x, binomial, control = ctl))
  ci <- suppressMessages(as.numeric(confint(m, parm = "(Intercept)", method = "profile", quiet = TRUE))); v <- as.data.frame(VarCorr(m))
  data.frame(analysis = name, ratings = nrow(x), raters = length(unique(x$participant_id)), items = length(unique(x$item_code)), p_model = plogis(fixef(m)[[1]]),
    ci_lo = plogis(ci[1]), ci_hi = plogis(ci[2]), p_lr = pchisq(max(0, 2 * as.numeric(logLik(m) - logLik(m0))), 1, lower.tail = FALSE),
    sd_rater = v$sdcor[v$grp == "participant_id"], sd_item = v$sdcor[v$grp == "item_code"])
}
cr <- d[d$arm == "crowd", ]; L <- list(Prolific = cr); for (y in sort(unique(cr$year))) L[[paste("Prolific, year", y)]] <- cr[cr$year == y, ]
L$Faculty <- d[d$arm == "faculty", ]
write.csv(do.call(rbind, lapply(names(L), function(n) fit(L[[n]], n))), a[2], row.names = FALSE)
