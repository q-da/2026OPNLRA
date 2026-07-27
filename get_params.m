function val = get_params(params, name, default)
    if isfield(params, name)
        val = params.(name);
    else
        val = default;
    end
end