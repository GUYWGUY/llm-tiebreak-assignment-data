# Robustness of the primary analysis on the Prolific ratings that chose a project (lme4::glmer).
# "supervisor" adds a random effect of the supervisor shown, with a profile-likelihood interval.
# "supervisor and projects" also adds a random effect of each project: it enters with +1 when the project is the model's choice and
# with -1 when it is the lottery's, because many projects appear once in each role. Wald interval.
# Input columns: y, pid, item, sup, mp (model's project), lp (lottery's project). The supervisors and projects of the items are not distributed.
suppressPackageStartupMessages({library(lme4); library(Matrix)})
a <- commandArgs(TRUE); d <- read.csv(a[1], stringsAsFactors = FALSE); ctl <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
L <- sort(unique(c(d$mp, d$lp))); d$project <- factor(rep_len(L, nrow(d)), levels = L)
m1 <- suppressMessages(glmer(y ~ 1 + (1 | pid) + (1 | item) + (1 | sup), d, binomial, control = ctl))
c1 <- suppressMessages(as.numeric(confint(m1, parm = "(Intercept)", method = "profile", quiet = TRUE)))
g <- suppressMessages(glFormula(y ~ 1 + (1 | pid) + (1 | item) + (1 | sup) + (1 | project), d, binomial, control = ctl)); rt <- g$reTrms
k <- which(names(rt$cnms) == "project"); r <- (rt$Gp[k] + 1):rt$Gp[k + 1]; n <- nrow(d); Zt <- rt$Zt
Z <- sparseMatrix(i = c(match(d$mp, L), match(d$lp, L)), j = c(1:n, 1:n), x = rep(c(1, -1), each = n), dims = c(length(L), n))
g$reTrms$Zt <- as(rbind(if (min(r) > 1) Zt[1:(min(r) - 1), , drop = FALSE], Z, if (max(r) < nrow(Zt)) Zt[(max(r) + 1):nrow(Zt), , drop = FALSE]), "CsparseMatrix")
f <- do.call(mkGlmerDevfun, g); o <- optimizeGlmer(f); f <- updateGlmerDevfun(f, g$reTrms); o <- optimizeGlmer(f, stage = 2)
m2 <- suppressMessages(mkMerMod(environment(f), o, g$reTrms, fr = g$fr)); b <- fixef(m2)[[1]]; se <- sqrt(vcov(m2)[1, 1])
write.csv(data.frame(analysis = c("supervisor", "supervisor and projects"), ratings = n, supervisors = length(unique(d$sup)), projects = length(L), projects_in_two_items = length(intersect(d$mp, d$lp)),
  p_model = plogis(c(fixef(m1)[[1]], b)), ci_lo = plogis(c(c1[1], b - 1.96 * se)), ci_hi = plogis(c(c1[2], b + 1.96 * se)), interval = c("profile", "Wald")), a[2], row.names = FALSE)
