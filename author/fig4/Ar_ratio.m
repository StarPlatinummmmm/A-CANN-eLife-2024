function [f_A,r_A] = Ar_ratio(Ar,L_diff)
    velocity = diff(L_diff);
    A_forward = Ar(velocity>=0);
    A_reverse = Ar(velocity<0);
    f_A = mean(A_forward);
    r_A = mean(A_reverse);
end

