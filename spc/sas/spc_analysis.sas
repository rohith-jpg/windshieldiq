/* SAS OnDemand for Academics: upload output/bi/process_measurements.csv and inspections.csv first */
proc import datafile="/home/&sysuserid/process_measurements.csv" out=meas dbms=csv replace; run;
proc import datafile="/home/&sysuserid/inspections.csv" out=insp dbms=csv replace; run;

/* Summary stats per line and variable */
proc means data=meas n mean std min max maxdec=2;
  class line variable;
  var value;
run;

/* Logistic regression: does shift / line predict a defect? */
data insp2; set insp; defect = (result ne "PASS"); run;
proc logistic data=insp2 descending;
  class line shift / param=ref;
  model defect = line shift;
run;
