function d = solve_J(J, My, Q, rhs)
% solve J d = rhs using the structure (19)
% J = I - My*(I - Q Q')
% My is diagonal with entries 0 or 1.
% We partition indices: I1 = {i | My(i,i)=1}, I2 = {i | My(i,i)=0}.
    m = size(Q,1);
    I1 = find(diag(My) == 1);
    I2 = find(diag(My) == 0);
    d = zeros(m,1);
    if isempty(I2)
        % all entries in I1
        Q1 = Q(I1,:);
        if size(Q1,1) >= size(Q1,2) && rank(Q1) == size(Q1,2)
            % solve Q1 Q1' d1 = rhs(I1)
            rhs1 = rhs(I1);
            d1 = (Q1 * Q1') \ rhs1;
            d(I1) = d1;
        else
            % Q1 not full column rank: use pseudo-inverse
            d(I1) = pinv(Q1 * Q1') * rhs(I1);
        end
    elseif isempty(I1)
        % all entries in I2
        d(I2) = rhs(I2);   % because J = I on I2
    else
        % mixed: formula (19)
        Q1 = Q(I1,:);
        Q2 = Q(I2,:);
        rhs1 = rhs(I1);
        rhs2 = rhs(I2);
        d2 = -rhs2;
        d(I2) = d2;
        % if size(Q1,1) >= size(Q1,2) && rank(Q1) == size(Q1,2)
        %     % solve Q1 Q1' d1 = -rhs1 + Q1 Q2' d2
        %     rhs1_mod = -rhs1 + Q1 * (Q2' * d2);
        %     d1 = (Q1 * Q1') \ rhs1_mod;
        % else
            rhs1_mod = -rhs1 + Q1 * (Q2' * d2);
            d1 = pinv(Q1 * Q1') * rhs1_mod;
        % end
        d(I1) = d1;
    end
end