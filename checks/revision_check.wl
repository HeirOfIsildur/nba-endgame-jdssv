Print[$Version];
p = Import[FileNameJoin[{DirectoryName[$InputFileName], "..", "results", "params_fitted.json"}], "RawJSON"];
bound[q_, dm_, off_, def_] := Module[{foul, upper},
  foul = 1 - dm (q 7/10 + (1 - q)/10)/2;
  upper = 1/10 + 1/8 + 13/20 (19/20 off + def + (1 - off - def) foul);
  100 (foul - upper)];
withResidual[r_] := bound[p["q"], p["rho_dm"], (1-r) p["rho_fg"], (1-r) (1-p["rho_fg"])];
Print[InputForm[N[{bound[3/4, 3/20, 3/20, 7/10], bound[3/4, p["rho_dm"], 3/20, 7/10], withResidual[0], withResidual[3/20]}]]];
(* Annis lower bounds with and without a residual foul, and the per-play shot law. *)
If[Round[10000 {withResidual[0], withResidual[3/20]}] =!= {9432, 20117}, Exit[1]];
mass = FullSimplify[m + (a - m) + sf + to + (1 - sf - to - a)];
If[mass =!= 1, Exit[1]];
Print["Shot mass: ", mass, "   fixed per-play three at 4 s: ", N[79/100 365/1000 9/10]];
