/* ************************************************************************
 * Copyright (C) 2020-2026 Advanced Micro Devices, Inc. All rights Reserved.
 * ************************************************************************ */
// This emulates the required functionality of boost::program_options

#pragma once

#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <map>
#include <ostream>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

// Regular expression for token delimiters (whitespace and commas)
static const std::regex program_options_regex{"[, \\f\\n\\r\\t\\v]+",
                                              std::regex_constants::optimize};

// Key by canonical name, but retain the user's spelling and value for diagnostics.
struct parsed_option
{
    std::string name;
    std::string text;
    const char* conversion_error = nullptr;

    [[noreturn]] void reject(const std::string& expected) const
    {
        throw std::invalid_argument("Invalid value for " + name + ": '" + text + "' (expected "
                                    + expected + ")");
    }

    void validate() const
    {
        if(conversion_error)
            reject(conversion_error);
    }
};
using variables_map = std::map<std::string, parsed_option>;

// Polymorphic base class to use with dynamic_cast
class value_base
{
protected:
    bool m_has_default = false;

public:
    bool has_default() const
    {
        return m_has_default;
    }

    virtual bool        parse(const std::string& text) const = 0;
    virtual const char* expected_format() const              = 0;
    virtual ~value_base()                                    = default;
};

// Value parameters
template <typename T>
class value : public value_base
{
    T* m_var; // Pointer to variable to be modified

public:
    // Constructor
    explicit value(T* var)
        : m_var(var)
    {
    }

    // Pointer to variable
    T* get_ptr() const
    {
        return m_var;
    }

    const char* expected_format() const override
    {
        if constexpr(std::is_floating_point_v<T>)
            return "a finite number";
        if constexpr(std::is_same_v<T, char>)
            return "a single character";
        if constexpr(std::is_integral_v<T>)
            return "an integer";
        return "text";
    }

    bool parse(const std::string& text) const override
    {
        if constexpr(std::is_same_v<T, std::string>)
        {
            *m_var = text;
        }
        else if constexpr(std::is_floating_point_v<T>)
        {
            // Unlike stream extraction, from_chars reports underflow to zero as out of range.
            const char* first = text.data();
            const char* last  = first + text.size();
            // Preserve the optional leading '+' accepted by stream extraction.
            if(first != last && *first == '+')
            {
                ++first;
                if(first != last && *first == '-')
                    return false;
            }
            T          parsed{};
            const auto result = std::from_chars(first, last, parsed);
            if(result.ec != std::errc{} || result.ptr != last || !std::isfinite(parsed))
                return false;
            *m_var = parsed;
        }
        else
        {
            // Reject overflow and partial matches such as "12rows" or "Transpose".
            std::istringstream input(text);
            T                  parsed{};
            if(!(input >> std::noskipws >> parsed) || input.peek() != std::char_traits<char>::eof())
                return false;
            if constexpr(std::is_unsigned_v<T>)
            {
                if(text.front() == '-')
                    return false;
            }
            *m_var = parsed;
        }
        return true;
    }

    // Allows default_value()
    value* operator->()
    {
        return this;
    }

    // Set default value
    value& default_value(T val)
    {
        *m_var        = std::move(val);
        m_has_default = true;
        return *this;
    }
};

// bool_switch is a value<bool>, which is handled specially
using bool_switch = value<bool>;

class options_description
{
    // desc_option describes a particular option
    class desc_option
    {
        std::string m_opts;
        value_base* m_val;
        std::string m_desc;

    public:
        desc_option& operator=(const desc_option&) = delete;
        // Constructor with options, value and description
        template <typename T>
        desc_option(std::string opts, value<T> val, std::string desc)
            : m_opts(std::move(opts))
            , m_val(new auto(std::move(val)))
            , m_desc(std::move(desc))
        {
        }

        // Constructor with options and description
        desc_option(std::string opts, std::string desc)
            : m_opts(std::move(opts))
            , m_val(nullptr)
            , m_desc(std::move(desc))
        {
        }

        // Copy constructor is deleted
        desc_option(const desc_option&) = delete;

        // Move constructor
        desc_option(desc_option&& other)
            : m_opts(std::move(other.m_opts))
            , m_val(other.m_val)
            , m_desc(std::move(other.m_desc))
        {
            other.m_val = nullptr;
        }

        // Destructor
        ~desc_option()
        {
            delete m_val;
        }

        // Accessors
        const std::string& get_opts() const
        {
            return m_opts;
        }

        const value_base* get_val() const
        {
            return m_val;
        }

        const std::string& get_desc() const
        {
            return m_desc;
        }

        parsed_option
            set_val(const std::string& name, const char* attached, int& argc, char**& argv) const
        {
            auto* flag = dynamic_cast<bool_switch*>(m_val);
            if(!m_val || flag)
            {
                if(attached)
                    throw std::invalid_argument(name + " does not take a value");
                if(flag)
                    *flag->get_ptr() = true;
                return {name, {}};
            }

            if(!attached)
            {
                // A following option is not a value. Allow negative numbers, including -.5.
                if(!argc)
                    throw std::invalid_argument("Missing value for " + name);
                const char* next = *argv;
                if(next[0] == '-'
                   && (next[1] == '-'
                       || (std::isalpha(static_cast<unsigned char>(next[1]))
                           && (next[2] == '\0' || next[2] == '='))))
                    throw std::invalid_argument("Missing value for " + name);
                attached = *argv++;
                --argc;
            }
            if(!*attached)
                throw std::invalid_argument("Missing value for " + name);
            parsed_option result{name, attached};
            // Defer conversion errors so a more specific validator can list the valid choices.
            if(!m_val->parse(result.text))
                result.conversion_error = m_val->expected_format();
            return result;
        }
    };

    // Description and option list
    std::string              m_desc;
    std::vector<desc_option> m_optlist;
    bool                     m_reject_duplicates = false;

    // desc_optionlist allows chains of options to be parenthesized
    class desc_optionlist
    {
        std::vector<desc_option>& m_list;

    public:
        explicit desc_optionlist(std::vector<desc_option>& list)
            : m_list(list)
        {
        }

        template <typename... Ts>
        desc_optionlist operator()(Ts&&... arg)
        {
            m_list.push_back(desc_option(std::forward<Ts>(arg)...));
            return *this;
        }
    };

public:
    // Constructor
    explicit options_description(std::string desc)
        : m_desc(std::move(desc))
    {
    }

    void reject_duplicates()
    {
        m_reject_duplicates = true;
    }

    // Start a desc_optionlist chain
    desc_optionlist add_options() &
    {
        return desc_optionlist(m_optlist);
    }

    // Parse an option at the current (argc, argv) position
    void parse_option(int& argc, char**& argv, variables_map& vm, bool ignoreUnknown = false) const
    {
        // Accept both --name value and --name=value.
        const std::string token(*argv);
        const auto        equal = token.find('=');
        const std::string name  = token.substr(0, equal);
        const char* attached    = equal == std::string::npos ? nullptr : token.c_str() + equal + 1;

        // Iterate across all options
        for(const auto& opt : m_optlist)
        {
            // Canonical name used for map
            std::string canonical_name;

            // Iterate across tokens in the opts
            for(std::sregex_token_iterator tok{
                    opt.get_opts().begin(), opt.get_opts().end(), program_options_regex, -1};
                tok != std::sregex_token_iterator();
                ++tok)
            {
                // The canonical name is a long option even for one-letter fields
                // such as --c and --s. One-letter aliases use a single dash.
                const bool first = canonical_name.empty();
                if(first)
                    canonical_name = tok->str();

                const char* prefix = !first && tok->length() == 1 ? "-" : "--";

                // If option matches
                if(name == prefix + tok->str())
                {
                    if(m_reject_duplicates)
                    {
                        const auto previous = vm.find(canonical_name);
                        if(previous != vm.end())
                            throw std::invalid_argument("Duplicate option " + name
                                                        + "; already specified as "
                                                        + previous->second.name);
                    }
                    ++argv;
                    --argc;

                    // Record explicit options even when their value matches the default.
                    auto result = opt.set_val(name, attached, argc, argv);
                    // Repeated options must not overwrite an earlier conversion error.
                    if(!m_reject_duplicates)
                        result.validate();
                    vm[canonical_name] = std::move(result);
                    return; // Return successfully
                }
            }
        }

        // No options were matched
        if(ignoreUnknown)
        {
            ++argv;
            --argc;
        }
        else
        {
            throw std::invalid_argument("Unrecognized option or argument: " + token);
        }
    }

    // Filter by the same canonical name used in variables_map, keeping aliases
    // and defaults together with the option they belong to.
    template <typename Include>
    std::ostream& print(std::ostream& os, Include include) const
    {
        for(const auto& opt : m_optlist)
        {
            std::sregex_token_iterator tok{
                opt.get_opts().begin(), opt.get_opts().end(), program_options_regex, -1};
            if(tok == std::sregex_token_iterator() || !include(tok->str()))
                continue;

            bool               first = true;
            const char*        delim = "";
            std::ostringstream left;

            // Iterate across tokens in the opts
            for(; tok != std::sregex_token_iterator(); ++tok, first = false, delim = " ")
            {
                const char* prefix = !first && tok->length() == 1 ? "-" : "--";
                left << delim << (first ? "" : "[ ") << prefix << tok->str() << (first ? "" : " ]");
            }

            // Print the default value of the variable type if it exists
            // We do not print the default value for bool
            const value_base* val = opt.get_val();
            if(val && !dynamic_cast<const value<bool>*>(val))
            {
                left << " arg";
                if(val->has_default())
                {
                    // We test all supported types with dynamic_cast and print accordingly
                    left << " (=";
                    if(dynamic_cast<const value<int32_t>*>(val))
                        left << *dynamic_cast<const value<int32_t>*>(val)->get_ptr();
                    else if(dynamic_cast<const value<uint32_t>*>(val))
                        left << *dynamic_cast<const value<uint32_t>*>(val)->get_ptr();
                    else if(dynamic_cast<const value<int64_t>*>(val))
                        left << *dynamic_cast<const value<int64_t>*>(val)->get_ptr();
                    else if(dynamic_cast<const value<uint64_t>*>(val))
                        left << *dynamic_cast<const value<uint64_t>*>(val)->get_ptr();
                    else if(dynamic_cast<const value<float>*>(val))
                        left << *dynamic_cast<const value<float>*>(val)->get_ptr();
                    else if(dynamic_cast<const value<double>*>(val))
                        left << *dynamic_cast<const value<double>*>(val)->get_ptr();
                    else if(dynamic_cast<const value<char>*>(val))
                        left << *dynamic_cast<const value<char>*>(val)->get_ptr();
                    else if(dynamic_cast<const value<std::string>*>(val))
                        left << *dynamic_cast<const value<std::string>*>(val)->get_ptr();
                    else
                        throw std::logic_error("Internal error: Unsupported data type");
                    left << ")";
                }
            }
            os << std::setw(36) << std::left << left.str() << " " << opt.get_desc() << "\n\n";
        }
        return os << std::flush;
    }

    friend std::ostream& operator<<(std::ostream& os, const options_description& d)
    {
        return d.print(os, [](const std::string&) { return true; });
    }
};

// Class representing command line parser
class parse_command_line
{
    variables_map m_vm;

public:
    parse_command_line(int                        argc,
                       char**                     argv,
                       const options_description& desc,
                       bool                       ignoreUnknown = false)
    {
        ++argv; // Skip argv[0]
        --argc;
        while(argc)
            desc.parse_option(argc, argv, m_vm, ignoreUnknown);
    }

    // Copy the variables_map
    friend void store(const parse_command_line& p, variables_map& vm)
    {
        vm = p.m_vm;
    }

    // Move the variables_map
    friend void store(parse_command_line&& p, variables_map& vm)
    {
        vm = std::move(p.m_vm);
    }
};

// Let the benchmark diagnose misspelled options and symbolic values before numeric errors.
inline void notify(const variables_map& vm)
{
    for(const auto& entry : vm)
        entry.second.validate();
}
