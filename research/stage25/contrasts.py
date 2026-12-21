# Each tuple specifies fixed families, control, treatment. Positive means treatment wins.
# Percentile tails .025/number_of_tests in each named group.
PANELS={
 'transfer':[
    ('a','R_s24','R_main'),('b','R_s24','R_main'),
    ('de','R_s24','R_main'),('abcdef','R_s24','R_main'),
    ('ab','D_before','D_main'),('abc','X_before','X_main')],
 'screen':[(group,mode+'_'+ctrl,mode+'_active') for group in ('abcdef','abde')
           for mode in ('S','T') for ctrl in ('coin','random','cover','predicted','prior','legacy')],
 'reversal':[(group,mode+'_'+ctrl+'_free',mode+'_active_free') for group,mode in
             [('abcdef','T'),('abc','X')] for ctrl in ('prior','random','cover','all','none')],
}
