#pragma once

// The definitions of dif_tape_group, for the inst_dif_group TUs only. Every other TU sees the
// declarations in dif_driver.hpp and calls into those TUs.

#include "admiral/detail/dif_driver.hpp"

#include <utility>

namespace admiral {
namespace detail {

template<typename T, bool Forward, bool Last, bool Chip>
struct dif_tape_end_maker {
    using fn_t = typename dif_step<T>::fn_t;
    template<std::size_t R>
    fn_t operator()() const noexcept {
        if constexpr (Last)
            return &dif_tape_step_last<T, Forward, R, Chip>;
        else if constexpr (Chip)
            return &dif_tape_step_first_chip<T, Forward, R>;
        else
            return &dif_tape_step_first<T, Forward, R>;
    }
};

// The dispatch without throw_on_no_match returns nullptr on a miss.
template<typename T, bool Forward, bool Last, bool Chip, std::size_t... Rs>
typename dif_step<T>::fn_t dif_tape_group_fn(std::size_t ip, dif_group<Chip, Rs...>) {
    return poet::dispatch(dif_tape_end_maker<T, Forward, Last, Chip>{},
                          poet::dispatch_param<std::integer_sequence<std::size_t, Rs...>>{ip});
}

template<typename T, bool Forward, typename Group>
auto dif_tape_group<T, Forward, Group>::first(std::size_t ip) -> fn_t {
    return dif_tape_group_fn<T, Forward, false>(ip, Group{});
}

template<typename T, bool Forward, typename Group>
auto dif_tape_group<T, Forward, Group>::last(std::size_t ip) -> fn_t {
    return dif_tape_group_fn<T, Forward, true>(ip, Group{});
}

}
}
